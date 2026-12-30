"""Write the aligned positive rewards, negative rewards and candidate IDs for LEASR."""

from preparation import require_new, stage_options

if __name__ == "__main__":
    args = stage_options("reward-values", __doc__)

from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from language_model import load_environment
from le_data import NEGATIVE_COUNT, SCORED_NEGATIVES, read_training, reward_prompt, sample_negatives


def score_rows(rows, count, domain, seed, score):
    """Generate each ID list once and score its first ten entries in that exact order."""
    rng = random.Random(seed)
    candidates = np.empty((len(rows), NEGATIVE_COUNT), dtype=np.int64)
    scores = np.empty((len(rows), 1 + SCORED_NEGATIVES), dtype=np.float32)
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        prompts = []
        for i, row in enumerate(batch, start):
            positive = row["action"]
            ids = sample_negatives(positive, count, NEGATIVE_COUNT, rng)
            candidates[i] = ids
            for item in [positive, *ids[:SCORED_NEGATIVES]]:
                prompts.append(reward_prompt(row, item, domain))
        values = np.asarray(score(prompts), dtype=np.float32)
        if values.shape != (len(prompts),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid reward scores starting at row {start}.")
        scores[start : start + len(batch)] = values.reshape(len(batch), 1 + SCORED_NEGATIVES)
    return scores[:, :1], scores[:, 1:], candidates


@torch.inference_mode()
def export_rewards(paths):
    outputs = (paths.positive_rewards, paths.negative_rewards, paths.negatives)
    require_new(*outputs)
    rows, count = read_training(paths)
    if count <= NEGATIVE_COUNT:
        raise ValueError(f"Expected at least {NEGATIVE_COUNT+1} items.")
    le, settings = load_environment(paths, count)
    positive, negative, ids = score_rows(
        rows,
        count,
        settings["domain"],
        settings["seed"],
        lambda texts: le.reward(texts).float().cpu().numpy(),
    )
    table = pd.DataFrame(
        {
            "row_index": np.repeat(np.arange(len(rows)), NEGATIVE_COUNT),
            "candidate_index": np.tile(np.arange(NEGATIVE_COUNT), len(rows)),
            "action_sample": ids.reshape(-1),
        }
    )
    # Write raw scores. Scaling and clipping happen once, in the recommender.
    with TemporaryDirectory(dir=paths.artifacts) as tmp:
        folder = Path(tmp)
        np.save(folder / paths.positive_rewards.name, positive)
        np.save(folder / paths.negative_rewards.name, negative)
        table.to_pickle(folder / paths.negatives.name)
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            (folder / path.name).rename(path)
    print(f"Saved {len(rows)} positive and {negative.size} negative rewards.")


if __name__ == "__main__":
    export_rewards(args.paths)
