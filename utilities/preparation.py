"""Input selection for the offline LE components."""

import argparse
import os
from pathlib import Path
import re

from lea_config import dataset_parser, parse_dataset


def relative_file(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise argparse.ArgumentTypeError("Provide a relative path within this dataset.")
    return path


def stage_options(stage, description, argv=None):
    parser = dataset_parser(description)
    if stage == "items":
        parser.add_argument("--lm", choices=("llama2", "mistral"), default="mistral")
    else:
        parser.add_argument(
            "--item-token-prefix",
            required=True,
            type=relative_file,
            help="Shard prefix under the dataset's models directory, excluding _N.pth.",
        )
    if stage in {"actions", "reward-values", "reward", "reward-state"}:
        parser.add_argument(
            "--domain", help="Category wording for prompts. Defaults to the dataset name."
        )
    if stage in {"actions", "reward-values", "states"}:
        parser.add_argument(
            "--adapter",
            required=True,
            type=relative_file,
            help="PEFT adapter directory under the dataset's models directory.",
        )
    if stage == "actions":
        parser.add_argument(
            "--teacher",
            required=True,
            type=relative_file,
            help="Candidate model weights under the dataset's models directory.",
        )
        parser.add_argument("--start-row", type=int, default=0)
        parser.add_argument("--stop-row", type=int, help="Exclusive end of this training slice.")
        parser.add_argument(
            "--output",
            type=relative_file,
            required=True,
            help="CSV filename under the dataset's actions directory.",
        )
    if stage == "reward-values":
        parser.add_argument(
            "--score-head",
            required=True,
            type=relative_file,
            help="Score head weights under the dataset's models directory.",
        )
        parser.add_argument(
            "--source",
            choices=("augmented", "positive", "negative"),
            default="augmented",
            help="Rows to score.",
        )
    args = parse_dataset(parser, argv)
    if hasattr(args, "domain") and args.domain is None:
        args.domain = args.dataset
    if stage == "actions":
        if args.start_row < 0 or (args.stop_row is not None and args.stop_row <= args.start_row):
            parser.error("Choose a nonempty slice with a nonnegative start.")
        args.output = args.paths.actions.parent / args.output
    for name in ("item_token_prefix", "adapter", "teacher", "score_head"):
        if hasattr(args, name):
            setattr(args, name, args.paths.models / getattr(args, name))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("LEA_CUDA_VISIBLE_DEVICES", "0"))
    return args


def token_shards(prefix):
    """Order files numerically and reject missing shard indices."""
    pattern = re.compile(re.escape(prefix.name) + r"_(\d+)\.pth")
    shards = []
    for path in prefix.parent.iterdir():
        match = pattern.fullmatch(path.name)
        if path.is_file() and match:
            shards.append((int(match.group(1)), path))
    shards.sort()
    if not shards or [i for i, _ in shards] != list(range(len(shards))):
        raise ValueError(f"Expected consecutive item shards from {prefix}_0.pth")
    return [path for _, path in shards]


def load_item_tokens(prefix, item_count, device):
    import torch

    shards = [torch.load(path, map_location="cpu") for path in token_shards(prefix)]
    tokens = torch.cat(shards, dim=0)
    if tokens.ndim != 2 or tokens.shape[0] != item_count:
        raise ValueError(f"Expected {item_count} item vectors, got shape {tuple(tokens.shape)}")
    return tokens.to(device)


def register_item_tokens(tokenizer, item_count):
    """Extend the tokenizer in memory, leaving the shared base vocabulary on disk untouched."""
    start = len(tokenizer)
    tokens = [f"ITEM_{i}" for i in range(item_count)]
    tokenizer.add_tokens(tokens)
    if tokenizer.convert_tokens_to_ids(tokens) != list(range(start, start + item_count)):
        raise ValueError("Item IDs must follow the original vocabulary in catalog order.")
