"""Build the twenty negative prompt pairs for each observed training action."""

from lea_config import dataset_parser, parse_dataset

if __name__ == "__main__":
    parser = dataset_parser(__doc__)
    parser.add_argument("--domain", help="Category wording. Defaults to the dataset name.")
    args = parse_dataset(parser)

import random

import numpy as np
import pandas as pd

from utils import load_json, score_prompt


def prepare_pairs(args):
    paths = args.paths
    domain = args.domain or args.dataset
    ids = pd.read_csv(paths.data / "item_metadata.csv")["item_idx"].to_numpy()
    if not np.array_equal(np.sort(ids), np.arange(len(ids))) or len(ids) < 21:
        raise ValueError(
            "Sampling 20 distinct negatives requires at least 21 consecutive item IDs."
        )
    rows = load_json(paths.sequence("train"))
    data = {
        key: []
        for key in ("state", "pos_sample_prompt", "neg_sample_prompt", "action_sample", "group_id")
    }
    for row in rows:
        action = row["action"]
        state = np.asarray(row["state"], dtype=np.int64)
        count = row["len_state"]
        positive = score_prompt(state, count, action, domain)
        negatives = np.random.choice(ids[ids != action], size=20, replace=False)
        group = random.random()
        for candidate in negatives:
            data["state"].append(state)
            data["pos_sample_prompt"].append(positive)
            data["neg_sample_prompt"].append(score_prompt(state, count, candidate, domain))
            data["action_sample"].append(candidate)
            data["group_id"].append(group)
    paths.reward_pairs.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_pickle(paths.reward_pairs)


if __name__ == "__main__":
    prepare_pairs(args)
