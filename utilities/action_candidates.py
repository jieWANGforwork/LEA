"""Candidate selection shared by the two action prompt formats."""

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from language_model import ItemLanguageModel
from lea_config import SEQUENCE_LENGTH
from preparation import load_item_tokens
from SASRecModules import MultiHeadAttention, PositionwiseFeedForward
from utils import Dataset_RM_Sample_distill_token, extract_axis_1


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
        state_hidden = extract_axis_1(ff_out, len_states - 1)
        supervised_output = self.s_fc(state_hidden).squeeze(1)
        return supervised_output


@torch.no_grad()
def select_actions(args, *, offset, verbalizers, max_length):
    paths = args.paths
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = pd.read_csv(paths.data / "item_metadata.csv")
    n_items = len(pd.read_csv(paths.data / "item_data.csv"))
    k = len(verbalizers) - 1
    if n_items < k + offset:
        raise ValueError(f"This candidate window requires at least {k + offset} items.")
    rows = Dataset_RM_Sample_distill_token(
        paths.sequence("train"), "train", items, pos_sample=True, k=k, domain=args.domain
    )
    stop = len(rows) if args.stop_row is None else args.stop_row
    if not args.start_row < stop <= len(rows):
        raise ValueError("The selected rows are outside the training split.")
    rows = rows.select(range(args.start_row, stop))
    loader = DataLoader(rows, batch_size=20, shuffle=False)

    tokens = load_item_tokens(args.item_token_prefix, n_items, device)
    teacher = SASRec(
        hidden_size=64, item_num=n_items, state_size=SEQUENCE_LENGTH, dropout=0.1, device=device
    ).to(device)
    state_dict = torch.load(args.teacher, map_location=device)
    missing, _ = teacher.load_state_dict(state_dict, strict=False)
    if missing:
        raise ValueError(f"Incomplete candidate model, missing {missing}")
    teacher.eval()
    lm = ItemLanguageModel("llama2", tokens, adapter=args.adapter).to(device)
    lm.eval()
    labels = [lm._tokenizer.convert_tokens_to_ids(word) for word in verbalizers]
    histories, predictions = [], []
    for batch in loader:
        states = torch.stack(batch["state"], dim=-1).to(device).long()
        scores = teacher(states, batch["len_state"].to(device).long())
        order = torch.argsort(scores, dim=-1)
        candidates = order[:, -(k + offset) : n_items - offset]
        lists = [
            ", ".join(f"{verbalizers[j + 1]} ITEM_{item}" for j, item in enumerate(row)) + "]. "
            for row in candidates.tolist()
        ]
        prompts = [
            before + choices + after
            for before, choices, after in zip(
                batch["pos_sample_prompt_pre"], lists, batch["pos_sample_prompt_post"]
            )
        ]
        logits = lm.encode(prompts, max_length, logits=True)
        probs = torch.softmax(logits[:, labels], dim=-1)
        selected = torch.argmax(probs[:, 1:], dim=1)
        histories.extend(states.tolist())
        predictions.extend(candidates[torch.arange(len(states)), selected].tolist())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"state": histories, "predict": predictions}).to_csv(args.output, index=False)
