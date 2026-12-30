"""Combine consecutive action slices in training-row order."""

import ast
import json

from lea_config import dataset_parser, parse_dataset
from preparation import relative_file, require_new


def merge(args):
    import pandas as pd

    paths = args.paths
    require_new(paths.actions)
    with paths.sequence("train").open(encoding="utf-8") as handle:
        train = json.load(handle)
    files = [paths.actions.parent / part for part in args.parts]
    if len(set(files)) != len(files) or paths.actions in files:
        raise ValueError("Provide distinct action slices and exclude the output file.")
    merged = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    if len(merged) != len(train):
        raise ValueError(f"Expected {len(train)} action rows, got {len(merged)}.")
    if "row_index" not in merged or merged["row_index"].tolist() != list(range(len(train))):
        raise ValueError("Action slices must cover consecutive training rows exactly once.")
    for i, state in enumerate(merged["state"]):
        if ast.literal_eval(state) != train[i]["state"]:
            raise ValueError(f"Action slice order differs from training data at row {i}.")
    n_items = len(pd.read_csv(paths.data / "item_data.csv"))
    predicted = merged["predict"]
    if not predicted.between(0, n_items - 1).all() or (predicted % 1 != 0).any():
        raise ValueError("Invalid predicted item ID.")
    merged[["row_index", "state", "predict"]].to_csv(paths.actions, index=False, mode="x")
    print(f"Saved {len(merged)} actions to {paths.actions}")


if __name__ == "__main__":
    parser = dataset_parser(__doc__)
    parser.add_argument(
        "--parts",
        nargs="+",
        required=True,
        type=relative_file,
        help="Ordered CSV files under the selected dataset's actions directory.",
    )
    merge(parse_dataset(parser))
