"""LEASR with offline language model states and a sequential ranking head."""

import math
import os
from dataclasses import asdict, dataclass

from lea_config import SEQUENCE_LENGTH, check_state_shapes, parse_leasr

if __name__ == "__main__":
    options = parse_leasr()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("LEA_CUDA_VISIBLE_DEVICES", "0"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, default_collate

from leasr_checkpoints import (
    NETWORKS,
    input_digests,
    open_run,
    random_state,
    restore_best,
    restore_random_state,
    resume_latest,
    save_checkpoint,
    seed_all,
    write_json,
)
from le_layers import ScoreLayer, ScoreLayer1
from evaluate import evaluate4LLMStateSAS
from SASRecModules import MultiHeadAttention, PositionwiseFeedForward
from utils import Dataset_sequence_model_ID, extract_axis_1, load_data_negative_sample_reward_State


class Prompted4Dist(nn.Module):
    """Map precomputed LM states without loading a language model."""

    def __init__(self, state_dim, projection_dim):
        super().__init__()
        # Preserve the existing module keys and parameter initialization order.
        self.score_head = ScoreLayer(state_dim)
        self.score_head1 = ScoreLayer1(state_dim, projection_dim)

    def forward(self, state):
        return self.score_head1(state)


class SASRecSQN(nn.Module):
    def __init__(
        self,
        hidden_size,
        item_num,
        state_size,
        dropout,
        discount,
        device,
        projection_dim,
        num_heads=1,
    ):
        super(SASRecSQN, self).__init__()

        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.dropout = nn.Dropout(dropout)
        self.discount = discount
        self.device = device
        self.item_embeddings = nn.Embedding(num_embeddings=item_num + 1, embedding_dim=hidden_size,)
        nn.init.normal_(self.item_embeddings.weight, 0, 0.01)
        self.positional_embeddings = nn.Embedding(
            num_embeddings=state_size, embedding_dim=hidden_size
        )
        nn.init.normal_(self.positional_embeddings.weight, 0, 0.01)

        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)

        # The ranking head only sees the sequence, while Q sees both states.
        self.s_fc = nn.Linear(hidden_size, item_num)

        self.dqn_fc1 = nn.Linear(self.hidden_size + projection_dim, self.item_num)

    def forward(
        self,
        states,
        len_states,
        actions,
        q_rewards,
        acc_target_Qs,
        acc_target_Qs_s,
        is_done,
        llm_states,
    ):
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        inputs_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        state_hidden = ff_out[torch.arange(len(states), device=states.device), len_states - 1]
        supervised_output = self.s_fc(state_hidden)

        state_hidden = torch.cat([state_hidden, llm_states], dim=1)
        acc_q_learning_outputs = self.dqn_fc1(state_hidden)
        acc_q_values = acc_q_learning_outputs[
            torch.arange(acc_q_learning_outputs.shape[0]), actions
        ]
        acc_target_Qs.masked_fill_(is_done.bool().reshape(-1, 1), 0.0)
        acc_max_actions = torch.argmax(acc_target_Qs_s, dim=-1)
        next_state_acc_q_values = acc_target_Qs[
            torch.arange(acc_target_Qs.shape[0]), acc_max_actions
        ]

        acc_targets = q_rewards + (self.discount * next_state_acc_q_values)
        acc_q_loss = torch.square(acc_targets.detach() - acc_q_values) * 0.5  # loss
        acc_q_loss = acc_q_loss.mean()
        q_indexed = acc_q_learning_outputs.gather(1, actions.unsqueeze(1)).detach()

        return supervised_output, acc_q_loss, q_indexed

    def forward_next_states(self, next_states, len_next_states, llm_next_states):
        next_states_emb = (
            self.item_embeddings(next_states) * self.item_embeddings.embedding_dim ** 0.5
        )
        next_states_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(next_states_emb)
        mask = torch.ne(next_states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        next_state_hidden = ff_out[
            torch.arange(len(next_states), device=next_states.device), len_next_states - 1
        ]
        next_state_hidden = torch.cat([next_state_hidden, llm_next_states], dim=1)
        acc_q_values_next = self.dqn_fc1(next_state_hidden)

        return acc_q_values_next

    def forward_eval(self, states, len_states, llm_states):
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        inputs_emb += self.positional_embeddings(torch.arange(self.state_size).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze(1)
        supervised_output = self.s_fc(state_hidden)
        return supervised_output


@dataclass(frozen=True)
class TrainingSettings:
    seed: int = 777
    batch_size: int = 200
    lr: float = 0.001
    q_lr: float = 0.00085
    head_lr: float = 0.000025
    dropout_rate: float = 0.4
    discount: float = 0.85
    clip: float = 0.0
    clip_max: float = 10.0
    delta: float = 0.075
    neg_q: float = 0.1
    eval_iter: int = 500
    eval_batch_size: int = 500
    patience: int = 12
    resample_epochs: int = 50


def build_optimizers(networks, llm_model, args):
    def network_optimizer(network):
        rec = [p for name, p in network.named_parameters() if not name.startswith("dqn_fc1.")]
        return torch.optim.Adam(
            [
                {"params": rec, "lr": args.lr},
                {"params": network.dqn_fc1.parameters(), "lr": args.q_lr},
            ]
        )

    optimizer1, optimizer2 = (network_optimizer(net) for net in networks)
    # Both networks share one projection and one set of Adam moments.
    optimizer_head1 = torch.optim.Adam(llm_model.score_head1.parameters(), lr=args.head_lr)
    return optimizer1, optimizer2, optimizer_head1


def apply_gradients(sqn_loss, optimizer, optimizer_head1):
    optimizer.zero_grad()
    optimizer_head1.zero_grad(set_to_none=True)
    sqn_loss.backward()
    if any(p.grad is None for group in optimizer_head1.param_groups for p in group["params"]):
        raise RuntimeError("The Q loss did not produce a gradient for score_head1.")
    optimizer.step()
    optimizer_head1.step()


def update(
    args,
    networks,
    llm_model,
    optimizers,
    batch,
    batch_idx,
    llm_states_tensor,
    llm_next_states_tensor,
    device,
):
    sasRecSQN1, sasRecSQN2 = networks
    optimizer1, optimizer2, optimizer_head1 = optimizers
    state = batch["state"]
    len_state = batch["len_state"]
    next_state = batch["next_state"]

    len_next_state = batch["len_next_state"]
    action = batch["action"]
    action_sample = batch["action_sample"]
    action_pos_sample = batch["action_pos_sample"]
    is_done = batch["is_done"]
    state = torch.stack(state, dim=-1).long()
    next_state = torch.stack(next_state, dim=-1).long()
    bz = len(len_state)
    llm_state = llm_states_tensor[
        batch_idx * args.batch_size : (batch_idx * args.batch_size + bz)
    ].to(device)
    llm_next_state = llm_next_states_tensor[
        batch_idx * args.batch_size : (batch_idx * args.batch_size + bz)
    ].to(device)

    pointer = np.random.randint(0, 2)
    if pointer == 0:
        main_QN = sasRecSQN1
        target_QN = sasRecSQN2
        optimizer = optimizer1

    else:
        main_QN = sasRecSQN2
        target_QN = sasRecSQN1
        optimizer = optimizer2

    main_QN.zero_grad()
    target_QN.zero_grad()

    reward_q = batch["reward"]
    reward_q_sample = batch["reward_sample"]
    reward_q_pos_sample = batch["reward_pos_sample"]

    action_pos_sample = action_pos_sample.reshape(-1)

    llm_state = llm_model(llm_state)
    llm_next_state = llm_model(llm_next_state)

    acc_target_Qs1 = target_QN.forward_next_states(
        next_state.to(device), len_next_state.to(device), llm_next_state
    )
    acc_target_Qs_selector1 = main_QN.forward_next_states(
        next_state.to(device), len_next_state.to(device), llm_next_state
    )

    acc_target_Qs1_sample = target_QN.forward_next_states(
        state.to(device), len_state.to(device), llm_state
    )
    acc_target_Qs_selector1_sample = main_QN.forward_next_states(
        state.to(device), len_state.to(device), llm_state
    )

    acc_target_Qs1_pos_sample = target_QN.forward_next_states(
        state.to(device), len_state.to(device), llm_state
    )
    acc_target_Qs_selector1_pos_sample = main_QN.forward_next_states(
        state.to(device), len_state.to(device), llm_state
    )

    supervised_out, acc_q_loss, q_indexed_pos = main_QN(
        state.to(device).long(),
        len_state.to(device).long(),
        action.to(device),
        reward_q.to(device),
        acc_target_Qs1.to(device),
        acc_target_Qs_selector1.to(device),
        is_done.to(device),
        llm_state,
    )

    supervised_out_pos_sample, acc_q_loss_pos_sample, q_indexed_pos_sample = main_QN(
        state.to(device).long(),
        len_state.to(device).long(),
        action_pos_sample.to(device),
        reward_q_pos_sample.to(device),
        acc_target_Qs1_pos_sample.to(device),
        acc_target_Qs_selector1_pos_sample.to(device),
        is_done.to(device),
        llm_state,
    )

    _, acc_q_loss_neg_sample, q_indexed_neg = main_QN(
        state.to(device).long(),
        len_state.to(device).long(),
        action_sample.to(device),
        reward_q_sample.to(device),
        acc_target_Qs1_sample.to(device),
        acc_target_Qs_selector1_sample.to(device),
        is_done.to(device),
        llm_state,
    )

    # Keep the second augmented forward pass so dropout consumes the same draws.
    main_QN(
        state.to(device).long(),
        len_state.to(device).long(),
        action_pos_sample.to(device),
        reward_q_pos_sample.to(device),
        acc_target_Qs1_sample.to(device),
        acc_target_Qs_selector1_sample.to(device),
        is_done.to(device),
        llm_state,
    )
    q_indexed_avg = (q_indexed_neg + q_indexed_pos) / 2
    advantage = q_indexed_pos - q_indexed_avg

    q_indexed_avg_pos_sample = (q_indexed_neg + q_indexed_pos_sample) / 2
    advantage_pos_sample = q_indexed_pos_sample - q_indexed_avg_pos_sample

    if args.clip >= 0:
        advantage = torch.clamp(advantage, args.clip, args.clip_max)
        advantage_pos_sample = torch.clamp(advantage_pos_sample, args.clip, args.clip_max)

    # Preserve batch-level weighting for both action types. The advantage column
    # multiplies the vector of example losses before the overall mean.
    supervised_loss = torch.mul(
        advantage, F.cross_entropy(supervised_out, action.to(device).long(), reduction="none"),
    ).mean()

    supervised_loss_pos_sample = torch.mul(
        advantage_pos_sample,
        F.cross_entropy(
            supervised_out_pos_sample, action_pos_sample.to(device).long(), reduction="none"
        ),
    ).mean()
    sqn_loss = (
        supervised_loss
        + acc_q_loss
        + args.delta * (supervised_loss_pos_sample + acc_q_loss_pos_sample)
        + args.neg_q * acc_q_loss_neg_sample
    )

    apply_gradients(sqn_loss, optimizer, optimizer_head1)
    return int(pointer), sqn_loss.detach()


TRAINING_FIELDS = (
    "state",
    "next_state",
    "len_state",
    "len_next_state",
    "action",
    "action_sample",
    "action_pos_sample",
    "is_done",
    "reward",
    "reward_sample",
    "reward_pos_sample",
)


def pack_training_data(load_rows, cycle, seed, device):
    # Negative resampling must not advance the model's dropout or role-selection streams.
    origin = random_state(device)
    try:
        seed_all(seed + cycle)
        rows = load_rows()
        if hasattr(rows, "select_columns"):
            rows = rows.select_columns(list(TRAINING_FIELDS))
        columns = rows[:]
        packed = {}
        for key in TRAINING_FIELDS:
            values = default_collate(columns[key])
            if isinstance(values, list):
                packed[key] = [value.to(device) for value in values]
            else:
                packed[key] = values.to(device)
        return packed
    finally:
        restore_random_state(origin, device)


def batch_at(packed, batch_idx, batch_size):
    span = slice(batch_idx * batch_size, (batch_idx + 1) * batch_size)
    return {
        key: [v[span] for v in values] if isinstance(values, list) else values[span]
        for key, values in packed.items()
    }


def validation_rows(loader, networks, pointer, step, device):
    rows = []
    for role, index in (("Main", pointer), ("Target", 1 - pointer)):
        model = networks[index]
        name = NETWORKS[index]
        print(f"Validation  step {step}  {role}  {name}")
        try:
            score, metrics, count = evaluate4LLMStateSAS(loader, model, device)
        finally:
            model.train()
        rows.append(
            dict(step=step, role=role, network=name, val_acc=score, metrics=metrics, n=count)
        )
    return rows


def test_selected(options, args, root, chosen, networks, head, device):
    # Fix the choice before opening the test split. Only the selected network is scored.
    write_json(root / "selection.json", chosen)
    model = restore_best(root, chosen, networks, head)
    test_data = Dataset_sequence_model_ID(options.paths.sequence("test"), "test")
    loader = DataLoader(test_data, batch_size=args.eval_batch_size, shuffle=False)
    print(f"Test  step {chosen['step']}  {chosen['role']}  {chosen['network']}")
    score, metrics, count = evaluate4LLMStateSAS(loader, model, device)
    result = dict(chosen=chosen, score=score, metrics=metrics, n=count)
    write_json(root / "test.json", result)
    return result


def train(options):
    args = TrainingSettings()
    inputs = options.paths.inputs("val")
    state_size = SEQUENCE_LENGTH
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    item_num = len(pd.read_csv(inputs["items"]))
    item_data_name = pd.read_csv(inputs["metadata"])
    if len(item_data_name) != item_num:
        raise ValueError("The item and metadata tables must have the same number of rows.")

    # Reward rows and both state matrices follow the order of the training split.
    positive = np.load(inputs["positive_rewards"], allow_pickle=False)
    negative = np.load(inputs["negative_rewards"], allow_pickle=False).reshape(-1, 10)
    reward_truth = torch.clamp(torch.tensor(positive / 10), -2, 2).tolist()
    reward_pos_sample = reward_truth
    reward_neg = torch.clamp(torch.tensor(negative / 10), -2, 2).tolist()

    def training_rows():
        return load_data_negative_sample_reward_State(
            inputs["train"],
            "train",
            item_data_name,
            reward_truth,
            reward_neg,
            True,
            reward_pos_sample,
            paths=options.paths,
        )

    n = len(reward_truth)
    if not n or len(reward_neg) != n:
        raise ValueError("Expected a nonempty reward pair for each training row.")
    llm_states = np.load(inputs["states"], allow_pickle=False)
    llm_next_states = np.load(inputs["next_states"], allow_pickle=False)
    check_state_shapes(llm_states.shape, llm_next_states.shape, n, options.state_dim)
    llm_states_tensor = torch.from_numpy(llm_states)
    llm_next_states_tensor = torch.from_numpy(llm_next_states)
    validation_data = Dataset_sequence_model_ID(inputs["evaluation"], "val")
    validation_loader = DataLoader(validation_data, batch_size=args.eval_batch_size, shuffle=False)
    batches = math.ceil(n / args.batch_size)
    spec = dict(
        dataset=options.dataset,
        items=item_num,
        train_rows=n,
        val_rows=len(validation_data),
        batches_per_epoch=batches,
        device=device.type,
        sequence_dim=options.sequence_dim,
        state_dim=options.state_dim,
        projection_dim=options.projection_dim,
        input_sha256=input_digests(inputs),
        **asdict(args),
    )
    root = open_run(options, spec)
    print(f"Run directory {root}", flush=True)
    seed_all(args.seed)

    llm_model = Prompted4Dist(options.state_dim, options.projection_dim).to(device)
    network_args = dict(
        hidden_size=options.sequence_dim,
        projection_dim=llm_model.score_head1.decoder.out_features,
        item_num=item_num,
        state_size=state_size,
        dropout=args.dropout_rate,
        discount=args.discount,
        device=device,
    )
    sasRecSQN1 = SASRecSQN(**network_args).to(device)
    sasRecSQN2 = SASRecSQN(**network_args).to(device)
    networks = (sasRecSQN1, sasRecSQN2)
    head = llm_model.score_head1
    optimizers = build_optimizers(networks, llm_model, args)
    print(f"Dataset {options.dataset}, {item_num} items, {n} training rows")
    print(
        f"Sequence {options.sequence_dim}, LM {options.state_dim} -> "
        f"{options.projection_dim}, Q input {sasRecSQN1.dqn_fc1.in_features}"
    )
    print(f"Adam learning rates: sequence {args.lr}, Q {args.q_lr}, projection {args.head_lr}")

    last = None
    if options.resume is not None:
        last = resume_latest(root, spec, networks, head, optimizers, device)
        print(f"Resuming from step {last['step']}")
    total_step = last["step"] if last else 0
    cycle = None
    while last is None or last["stale"] < args.patience:
        epoch, batch_idx = divmod(total_step, batches)
        if cycle != epoch // args.resample_epochs:
            cycle = epoch // args.resample_epochs
            packed = pack_training_data(training_rows, cycle, args.seed, device)

        batch = batch_at(packed, batch_idx, args.batch_size)
        pointer, loss = update(
            args,
            networks,
            llm_model,
            optimizers,
            batch,
            batch_idx,
            llm_states_tensor,
            llm_next_states_tensor,
            device,
        )
        total_step += 1
        if total_step % 100 == 0:
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss at step {total_step}")
            print(f"Epoch {epoch}  step {total_step}  loss {loss.item():.6f}")
        if total_step % args.eval_iter == 0:
            rows = validation_rows(validation_loader, networks, pointer, total_step, device)
            last = save_checkpoint(
                root,
                spec,
                networks,
                head,
                optimizers,
                rows,
                last,
                total_step,
                pointer,
                loss,
                device,
            )
            best = last["best"]
            print(
                f"Best step {best['step']}  {best['role']}  {best['network']}  "
                f"score {best['val_acc']:.9f}  patience {last['stale']}/{args.patience}",
                flush=True,
            )

    return test_selected(options, args, root, last["best"], networks, head, device)


if __name__ == "__main__":
    train(options)
