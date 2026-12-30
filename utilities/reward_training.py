"""Shared training loop for the reward and joint state objectives."""

import pandas as pd
import torch
from torch.utils.data import DataLoader

from language_model import ItemLanguageModel
from preparation import load_item_tokens
from utils import Dataset_RM_Sample_distill_token_cosine


def pairwise_loss(lm, batch, max_length, *, last_position=False):
    def score(key):
        hidden = lm.encode(batch[key], max_length, last_position=last_position)
        return lm.score_head(hidden)

    difference = score("truth_score_prompt") - score("neg_score_prompt")
    return -torch.log(torch.sigmoid(difference) + 1e-10).mean()


def train_reward(args, objective, *, family, joint=False, padding_side=None):
    paths = args.paths
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    item_count = len(pd.read_csv(paths.data / "item_data.csv"))
    metadata = pd.read_csv(paths.data / "item_metadata.csv")
    item_tokens = load_item_tokens(args.item_token_prefix, item_count, device)
    lm = ItemLanguageModel(family, item_tokens, joint=joint, padding_side=padding_side).to(device)
    if joint:
        lm.train()
    optimizer = torch.optim.Adam(lm.parameters(), lr=0.00001)
    rows = Dataset_RM_Sample_distill_token_cosine(
        paths.sequence("train"), "train", metadata, domain=args.domain
    )
    loader = DataLoader(rows, batch_size=10, shuffle=joint)
    output = paths.models / ("generation" if joint else "item_token") / family
    output = output / ("joint" if joint else "cosine")

    total_step = 0
    for epoch in range(10):
        for batch in loader:
            loss = objective(lm, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_step += 1
            if total_step % 100 == 0:
                print(f"Epoch {epoch + 1} step {total_step} loss {loss.item():.6f}")
                output.mkdir(parents=True, exist_ok=True)
                lm._generator.save_pretrained(output / f"checkpoints{total_step}")
                torch.save(lm.score_head.state_dict(), output / f"score_head{total_step}.pth")
                if joint:
                    torch.save(lm.score_head1.state_dict(), output / f"score_head1{total_step}.pth")
