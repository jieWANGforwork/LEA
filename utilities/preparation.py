"""CLI and paths for the offline language-model environment (LE)."""

import argparse
import os
from pathlib import Path
import re

from lea_config import dataset_parser, parse_dataset, positive_int

ITEM_STEPS = 300
ITEM_LR = 5e-3
DEFAULT_SEED = 777
ITEM_PREFIX = Path("token_inversion") / "mistral" / f"items_float16_{ITEM_STEPS}"


def relative_file(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise argparse.ArgumentTypeError("Provide a relative path within this dataset.")
    return path


def stage_options(stage, description, argv=None):
    parser = dataset_parser(description)
    if stage in {"items", "reward-state"}:
        parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    if stage == "items":
        # Older invocations explicitly selected the Mistral backbone.
        parser.add_argument("--lm", choices=("mistral",), help=argparse.SUPPRESS)
    if stage == "reward-state":
        parser.add_argument("--domain", help="Prompt category. Defaults to the dataset name.")
        parser.add_argument("--batch-size", type=positive_int, default=10)
        parser.add_argument(
            "--item-token-prefix",
            type=relative_file,
            default=ITEM_PREFIX,
            help="Mistral item shard prefix under models/ (default %(default)s).",
        )
    if stage == "actions":
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "--candidates",
            type=relative_file,
            help="Ordered top-five JSON file under the dataset's input directory.",
        )
        source.add_argument(
            "--teacher",
            type=relative_file,
            help="Existing sequence ranker checkpoint under models/ to supply the top five.",
        )
        parser.add_argument("--start-row", type=int, default=0)
        parser.add_argument("--stop-row", type=int, help="Exclusive end of this training slice.")
        parser.add_argument("--output", type=relative_file, help="Slice filename under actions/.")
    args = parse_dataset(parser, argv)
    if hasattr(args, "seed") and not 0 <= args.seed < 2 ** 32:
        parser.error("The seed must be a nonnegative 32-bit integer.")
    if stage == "reward-state":
        args.domain = args.domain or args.dataset
    if stage == "actions":
        if args.start_row < 0 or (args.stop_row is not None and args.stop_row <= args.start_row):
            parser.error("Choose a nonempty slice with a nonnegative start.")
        if args.candidates:
            args.candidates = args.paths.data / args.candidates
        else:
            args.teacher = args.paths.models / args.teacher
        if args.output:
            args.output = args.paths.actions.parent / args.output
        else:
            args.output = args.paths.actions
        if (args.start_row or args.stop_row is not None) and args.output == args.paths.actions:
            parser.error("Use --output with a separate filename for a slice.")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("LEA_CUDA_VISIBLE_DEVICES", "0"))
    return args


def require_new(*paths):
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists. Choose a fresh --artifact-root.")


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

    shards = [
        torch.load(path, map_location="cpu", weights_only=True) for path in token_shards(prefix)
    ]
    tokens = torch.cat(shards, dim=0)
    if tokens.ndim != 2 or tokens.shape[0] != item_count:
        raise ValueError(f"Expected {item_count} item vectors, got shape {tuple(tokens.shape)}")
    return tokens.detach().to(device)


def register_item_tokens(tokenizer, item_count):
    """Extend the tokenizer in memory, leaving the shared base vocabulary on disk untouched."""
    start = len(tokenizer)
    tokens = [f"ITEM_{i}" for i in range(item_count)]
    tokenizer.add_tokens(tokens)
    if tokenizer.convert_tokens_to_ids(tokens) != list(range(start, start + item_count)):
        raise ValueError("Item IDs must follow the original vocabulary in catalog order.")
