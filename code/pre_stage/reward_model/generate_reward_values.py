"""Score prepared action or reward prompts with a Llama 2 reward adapter."""

from preparation import load_item_tokens, stage_options

if __name__ == "__main__":
    args = stage_options("reward-values", __doc__)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from language_model import ItemLanguageModel
from utils import reward_prompt_rows


@torch.no_grad()
def score_rows(args):
    paths = args.paths
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = pd.read_csv(paths.data / "item_data.csv")
    tokens = load_item_tokens(args.item_token_prefix, len(items), device)
    negative = args.source == "negative"
    rows = reward_prompt_rows(
        paths.sequence("train"),
        negative,
        args.source == "augmented",
        paths=paths,
        domain=args.domain,
    )
    lm = ItemLanguageModel("llama2", tokens, adapter=args.adapter, checkpointing=False)
    lm.score_head.load_state_dict(torch.load(args.score_head, map_location="cpu"))
    lm.to(device)
    lm.eval()
    prompt = "neg_sample_prompt" if negative else "pos_sample_prompt"
    scores, actions = [], []
    for batch in DataLoader(rows, batch_size=40, shuffle=False):
        hidden = lm.encode(batch[prompt], 100)
        scores.append(lm.score_head(hidden).cpu().numpy().reshape(-1, 1))
        actions.append(batch["action_sample"].cpu().numpy())
    output = paths.artifacts / "rewards"
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / f"{args.source}_scores.npy", np.concatenate(scores, axis=0))
    np.save(output / f"{args.source}_actions.npy", np.concatenate(actions, axis=0))


if __name__ == "__main__":
    score_rows(args)
