"""Obtain a top-five list from an existing ranker or a file, then prompt LE once."""

import pandas as pd
import torch
from torch import nn

from language_model import load_environment
from le_data import LABELS, action_prompt, label_ids, read_candidates, read_training
from lea_config import SEQUENCE_LENGTH
from preparation import require_new
from SASRecModules import MultiHeadAttention, PositionwiseFeedForward


class SASRec(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, device, num_heads=1):
        super(SASRec, self).__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.dropout = nn.Dropout(dropout)
        self.device = device
        self.item_embeddings = nn.Embedding(num_embeddings=item_num + 1, embedding_dim=hidden_size)
        nn.init.normal_(self.item_embeddings.weight, 0, 0.01)
        self.positional_embeddings = nn.Embedding(
            num_embeddings=state_size, embedding_dim=hidden_size
        )
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)
        self.s_fc = nn.Linear(hidden_size, item_num)

    def forward(self, states, len_states):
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
        return supervised_output


def rank_candidates(checkpoint, rows, count, device):
    """Read only the supervised head and encoder of an existing 64-dimensional ranker."""
    teacher = SASRec(64, count, SEQUENCE_LENGTH, 0.1, device).to(device)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    missing, _ = teacher.load_state_dict(weights, strict=False)
    if missing:
        raise ValueError(f"Incomplete candidate model, missing {missing}")
    teacher.eval()
    candidates = []
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        states = torch.tensor([row["state"] for row in batch], device=device)
        lengths = torch.tensor([row["len_state"] for row in batch], device=device)
        scores = teacher(states, lengths)
        candidates.extend(scores.topk(len(LABELS), dim=1).indices.tolist())
    return candidates


def prompt_actions(rows, candidates, domain, choose):
    if len(rows) != len(candidates):
        raise ValueError("One candidate list is required per history.")
    predictions = []
    for start in range(0, len(rows), 20):
        batch = rows[start : start + 20]
        lists = candidates[start : start + len(batch)]
        prompts = [action_prompt(row, items, domain) for row, items in zip(batch, lists)]
        positions = choose(prompts)
        if len(positions) != len(batch) or any(not 0 <= j < len(LABELS) for j in positions):
            raise ValueError("LE must select one of five positions per history.")
        predictions.extend(items[j] for items, j in zip(lists, positions))
    return predictions


@torch.inference_mode()
def select_actions(args):
    paths = args.paths
    require_new(args.output)
    rows, count = read_training(paths)
    if count < len(LABELS):
        raise ValueError("At least five items are required.")
    start = args.start_row
    stop = len(rows) if args.stop_row is None else args.stop_row
    if not start < stop <= len(rows):
        raise ValueError("The selected rows are outside the training split.")
    selected = rows[start:stop]
    if args.candidates:
        lists = read_candidates(args.candidates, rows, count)[start:stop]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lists = rank_candidates(args.teacher, selected, count, device)
    le, settings = load_environment(paths, count)
    labels = label_ids(le.tokenizer)
    predicted = prompt_actions(
        selected, lists, settings["domain"], lambda prompts: le.choose(prompts, labels)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "row_index": range(start, stop),
            "state": [row["state"] for row in selected],
            "predict": predicted,
        }
    ).to_csv(args.output, index=False, mode="x")
    print(f"Saved {len(predicted)} augmented actions to {args.output}")
