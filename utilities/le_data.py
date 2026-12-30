"""Training rows and prompts shared by the three uses of LE."""

import hashlib
import json
import random

import pandas as pd

from lea_config import SEQUENCE_LENGTH
from preparation import token_shards

NEGATIVE_COUNT = 20
SCORED_NEGATIVES = 10
LABELS = ("A", "B", "C", "D", "E")


def read_training(paths):
    count = len(pd.read_csv(paths.data / "item_data.csv"))
    ids = pd.read_csv(paths.data / "item_metadata.csv", usecols=["item_idx"])["item_idx"]
    if count < 2 or ids.tolist() != list(range(count)):
        raise ValueError("Expected metadata in consecutive item ID order starting at zero.")
    with paths.sequence("train").open(encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows:
        raise ValueError("A nonempty training split is required.")
    for i, row in enumerate(rows):
        for key in ("state", "next_state"):
            data, length = row[key], row["len_" + key]
            if (
                type(length) is not int
                or not 1 <= length <= SEQUENCE_LENGTH
                or len(data) != SEQUENCE_LENGTH
                or any(type(v) is not int or not 0 <= v < count for v in data[:length])
                or data[length:] != [count] * (SEQUENCE_LENGTH - length)
            ):
                raise ValueError(f"Check {key}, length or right padding at training row {i}.")
        if type(row["action"]) is not int or not 0 <= row["action"] < count:
            raise ValueError(f"Invalid observed item at training row {i}.")
    return rows, count


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_signature(paths, prefix):
    sources = [
        paths.data / "item_data.csv",
        paths.data / "item_metadata.csv",
        paths.sequence("train"),
        *token_shards(prefix),
    ]
    return [file_digest(path) for path in sources]


def history(row, key="state"):
    return " ".join(f"ITEM_{i}" for i in row[key][: row["len_" + key]])


def user_prompt(row, domain):
    return f"The user interacted with these {domain} items in chronological order: {history(row)}."


def reward_prompt(row, item, domain):
    return (
        f"{user_prompt(row, domain)} "
        f"How likely is ITEM_{item} to be the next item based on this history?"
    )


def sample_negatives(observed, count, k, rng):
    """Sample without replacement in a catalog with the observed ID removed."""
    if count <= k:
        raise ValueError(f"Sampling {k} negatives requires at least {k + 1} items.")
    return [v + (v >= observed) for v in rng.sample(range(count - 1), k)]


def learning_examples(rows, count, domain, seed):
    """Use the same 10% subset for both objectives. Never sample validation or test rows."""
    rng = random.Random(seed)
    chosen = rng.sample(range(len(rows)), max(1, len(rows) // 10))
    examples = []
    for i in chosen:
        row = rows[i]
        action = row["action"]
        negative = sample_negatives(action, count, 1, rng)[0]
        examples.append(
            {
                "history": history(row),
                "action": action,
                "positive": reward_prompt(row, action, domain),
                "negative": reward_prompt(row, negative, domain),
            }
        )
    return examples


def read_candidates(path, rows, count):
    with path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or len(records) != len(rows):
        raise ValueError("Supply exactly one top-five list per training row.")
    result = []
    for i, (record, row) in enumerate(zip(records, rows)):
        if (
            not isinstance(record, dict)
            or record.get("state") != row["state"]
            or record.get("row_index") != i
        ):
            raise ValueError(f"Candidate order differs from the training split at row {i}.")
        items = record.get("candidates")
        if (
            not isinstance(items, list)
            or len(items) != len(LABELS)
            or any(type(v) is not int or not 0 <= v < count for v in items)
            or len(set(items)) != len(LABELS)
        ):
            raise ValueError(f"Expected five distinct in-range candidate IDs at row {i}.")
        result.append(items)
    return result


def action_prompt(row, candidates, domain):
    if len(candidates) != len(LABELS):
        raise ValueError("Action selection requires five candidates.")
    choices = ", ".join(f"{label}. ITEM_{i}" for label, i in zip(LABELS, candidates))
    return (
        f"{user_prompt(row, domain)} From these five items [{choices}], "
        "which is the user most likely to choose next? Answer with one letter. Answer:"
    )


def label_ids(tokenizer):
    """Resolve next-token labels in context, including the word boundary."""
    prefix = tokenizer.encode("Answer:", add_special_tokens=False)
    result = []
    for label in LABELS:
        ids = tokenizer.encode(f"Answer: {label}", add_special_tokens=False)
        if ids[:-1] != prefix or not ids or ids[-1] in tokenizer.all_special_ids:
            raise ValueError(f"Label {label} is not a single next token for this tokenizer.")
        result.append(ids[-1])
    if len(set(result)) != len(LABELS):
        raise ValueError("Candidate labels must have distinct token IDs.")
    return result
