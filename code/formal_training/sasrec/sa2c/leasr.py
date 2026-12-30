"""LEASR with offline language model states and a sequential ranking head."""

import os
import time

from lea_config import SEQUENCE_LENGTH, check_state_shapes, parse_leasr

if __name__ == "__main__":
    options = parse_leasr()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("LEA_CUDA_VISIBLE_DEVICES", "0"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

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
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze(1)
        supervised_output = self.s_fc(state_hidden)

        state_hidden = torch.cat([state_hidden, llm_states], dim=1)
        acc_q_learning_outputs = self.dqn_fc1(state_hidden)
        acc_q_values = acc_q_learning_outputs[
            torch.arange(acc_q_learning_outputs.shape[0]), actions
        ]
        for index in range(acc_target_Qs.shape[0]):
            if is_done[index]:
                acc_target_Qs[index] = torch.zeros([1, self.item_num])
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
        next_state_hidden = extract_axis_1(ff_out, len_next_states - 1).squeeze(1)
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


class TrainingSettings:
    eval_iter = 500
    epochs = 30
    batch_size = 100
    lr = 0.0001
    dropout_rate = 0.1
    discount = 0.5
    clip = 0
    clip_max = 20
    delta = 0.02


def train(options):
    args = TrainingSettings()
    inputs = options.paths.inputs(options.eval_split)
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

    train_data = training_rows()
    llm_states = np.load(inputs["states"], allow_pickle=False)
    llm_next_states = np.load(inputs["next_states"], allow_pickle=False)
    check_state_shapes(llm_states.shape, llm_next_states.shape, len(train_data), options.state_dim)
    llm_states_tensor = torch.from_numpy(llm_states)
    llm_next_states_tensor = torch.from_numpy(llm_next_states)
    eval_data = Dataset_sequence_model_ID(inputs["evaluation"], options.eval_split)
    eval_loader = DataLoader(eval_data, batch_size=500, shuffle=False)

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
    optimizer1 = torch.optim.Adam(sasRecSQN1.parameters(), lr=args.lr)
    optimizer2 = torch.optim.Adam(sasRecSQN2.parameters(), lr=args.lr)
    print(f"Dataset {options.dataset}, {item_num} items, {len(train_data)} training rows")
    print(
        f"Sequence {options.sequence_dim}, LM {options.state_dim} -> "
        f"{options.projection_dim}, Q input {sasRecSQN1.dqn_fc1.in_features}"
    )
    epoch_times = []
    total_step = 0
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False, num_workers=1)
    for epoch in range(args.epochs):
        if epoch > 5 and epoch % 50 == 0:
            train_data = training_rows()
            train_loader = DataLoader(
                train_data, batch_size=args.batch_size, shuffle=False, num_workers=2
            )

        sasRecSQN1.train()
        sasRecSQN2.train()
        start_time = time.time()

        for batch_idx, batch in enumerate(train_loader):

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

            _, acc_q_loss_sample_pos, _ = main_QN(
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

            supervised_loss = torch.mul(
                advantage,
                F.cross_entropy(supervised_out, action.to(device).long(), reduction="none"),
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
                + 0.1 * acc_q_loss_neg_sample
            )

            optimizer.zero_grad()
            sqn_loss.backward()
            optimizer.step()

            total_step += 1

            if total_step % 20 == 0:
                print(f"Epoch {epoch}  step {total_step}  loss {sqn_loss.item():.6f}")
            if total_step % args.eval_iter == 0:
                for role, model in (("Main", main_QN), ("Target", target_QN)):
                    network = "SQN1" if model is sasRecSQN1 else "SQN2"
                    print(f"{options.eval_split}  step {total_step}  {role}  {network}")
                    evaluate4LLMStateSAS(eval_loader, model, device)
                    model.train()

        epoch_times.append(time.time() - start_time)
        print(f"Epoch {epoch + 1}/{args.epochs} took {epoch_times[-1]:.1f}s")
    print(f"Total training time {sum(epoch_times):.1f}s")


if __name__ == "__main__":
    train(options)
