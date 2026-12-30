#!/usr/bin/env python3
"""Inspect the inputs of a selected LEASR dataset without importing the model."""

import ast
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))

from lea_config import ROOT, SEQUENCE_LENGTH, check_state_shapes, leasr_parser, parse_leasr


def validate_sources():
    for directory in ("code", "utilities", "scripts"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def sequence_count(path, items, evaluation=False):
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty list in {path}")
    required = {"state", "len_state", "next_state", "len_next_state", "action", "is_done"}
    if evaluation:
        required.update(("state_name", "next_state_name", "action_name"))
    for line, row in enumerate(rows, start=1):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"{path} row {line} lacks {sorted(missing)}")
        for key in ("state", "next_state"):
            vector = row[key]
            count = row["len_" + key]
            if len(vector) != SEQUENCE_LENGTH or not 1 <= count <= SEQUENCE_LENGTH:
                raise ValueError(f"Invalid {key} length in {path} row {line}")
            if any(x < 0 or x >= items for x in vector[:count]) or any(
                x != items for x in vector[count:]
            ):
                raise ValueError(f"Invalid {key} IDs or padding in {path} row {line}")
        if not 0 <= row["action"] < items:
            raise ValueError(f"Invalid action in {path} row {line}")
    return len(rows)


def validate_inputs(inputs, state_dim):
    import numpy as np
    import pandas as pd

    items = len(pd.read_csv(inputs["items"]))
    if items < 2 or len(pd.read_csv(inputs["metadata"])) != items:
        raise ValueError("Check the item count and metadata table.")
    n = sequence_count(inputs["train"], items)
    m = sequence_count(inputs["evaluation"], items, evaluation=True)

    def array(key):
        return np.load(inputs[key], mmap_mode="r", allow_pickle=False)

    current, following = array("states"), array("next_states")
    check_state_shapes(current.shape, following.shape, n, state_dim)
    if current.dtype != np.float32 or following.dtype != np.float32:
        raise ValueError("Both state arrays must use float32.")
    positive, negative = array("positive_rewards"), array("negative_rewards")
    if positive.shape != (n, 1):
        raise ValueError(f"Expected positive rewards of shape ({n}, 1).")
    if negative.shape not in {(10 * n, 1), (n, 10)}:
        raise ValueError("Expected ten ordered negative rewards per training row.")
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError("All reward scores must be finite.")

    action_table = pd.read_csv(inputs["actions"])
    negative_table = pd.read_pickle(inputs["negatives"])
    actions = action_table["predict"]
    candidates = negative_table["action_sample"]
    for label, values, expected in (
        ("actions", actions, n),
        ("negative candidates", candidates, 20 * n),
    ):
        if len(values) != expected or values.isna().any():
            raise ValueError(f"Expected {expected} nonempty {label}.")
        if not values.between(0, items - 1).all() or (values % 1 != 0).any():
            raise ValueError(f"Out-of-range or non-integer item IDs in {label}.")
    # Older prepared tables may lack indices. Check every index when available.
    if "row_index" in action_table and not np.array_equal(action_table["row_index"], np.arange(n)):
        raise ValueError("Augmented action rows are out of order.")
    if "row_index" in negative_table and not np.array_equal(
        negative_table["row_index"], np.repeat(np.arange(n), 20)
    ):
        raise ValueError("Negative candidate groups are out of order.")
    if "candidate_index" in negative_table and not np.array_equal(
        negative_table["candidate_index"], np.tile(np.arange(20), n)
    ):
        raise ValueError("Negative candidate positions do not match reward order.")
    indexed_actions = "state" in action_table and "row_index" in action_table
    if indexed_actions or "candidate_index" in negative_table:
        with inputs["train"].open(encoding="utf-8") as handle:
            train = json.load(handle)
        if indexed_actions:
            for i, state in enumerate(action_table["state"]):
                if ast.literal_eval(state) != train[i]["state"]:
                    raise ValueError(f"Action history differs at row {i}.")
        if "candidate_index" in negative_table:
            groups = candidates.to_numpy().reshape(n, 20)
            observed = np.array([row["action"] for row in train])
            if (groups == observed[:, None]).any() or (np.diff(np.sort(groups, axis=1)) == 0).any():
                raise ValueError("Expected 20 distinct negatives excluding the observed item.")
    print(f"{items} items, {n} training rows, {m} evaluation rows")


def main():
    parser = leasr_parser(__doc__, checker=True)
    parser.add_argument(
        "--layout-only",
        action="store_true",
        help="Show resolved paths and dimensions without reading any dataset files.",
    )
    args = parse_leasr(parser)
    validate_sources()
    inputs = args.paths.inputs(args.eval_split)
    print(f"Dataset {args.dataset}, evaluation split {args.eval_split}")
    print(
        f"Sequence {args.sequence_dim}, LM {args.state_dim} -> {args.projection_dim}, "
        f"Q input {args.sequence_dim + args.projection_dim}"
    )
    for key, path in inputs.items():
        print(f"{key:18} {path}")
    if args.layout_only:
        return 0
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        parser.error("Missing input files\n" + "\n".join(missing))
    try:
        validate_inputs(inputs, args.state_dim)
    except (ValueError, KeyError, TypeError, OSError, IndexError, SyntaxError) as exc:
        parser.error(str(exc))
    print("Input shapes, counts and item ranges passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
