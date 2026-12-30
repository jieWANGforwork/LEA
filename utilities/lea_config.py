"""Dataset locations and command-line options shared by LE and LEASR.

This module deliberately has no ML dependencies. Requesting --help or inspecting
the input layout never loads model weights or initializes a device.
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_LENGTH = 10
DEFAULT_SEQUENCE_DIM = 64
DEFAULT_STATE_DIM = 4096


def dataset_name(value):
    if not re.fullmatch(r"[\w][\w.-]*", value) or value.endswith("."):
        raise argparse.ArgumentTypeError("Use a dataset name, not a path.")
    return value


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


@dataclass(frozen=True)
class DatasetPaths:
    """Inputs and outputs for exactly one selected dataset."""

    dataset: str
    data_root: Path = ROOT / "data" / "external"
    artifact_root: Path = ROOT / "artifacts"

    def __post_init__(self):
        dataset_name(self.dataset)

    @property
    def data(self):
        return self.data_root / self.dataset

    def sequence(self, split):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}")
        return self.data / f"{self.dataset}_{split}_data_sequence{SEQUENCE_LENGTH}_id_title.json"

    @property
    def artifacts(self):
        return self.artifact_root / self.dataset

    @property
    def models(self):
        return self.artifacts / "models"

    @property
    def states(self):
        return self.artifacts / "states"

    @property
    def actions(self):
        return self.artifacts / "actions" / "augmented_actions.csv"

    @property
    def negatives(self):
        return self.artifacts / "datasets" / "RM_dist_item_token_llama_neg_samples20.pkl"

    @property
    def reward_pairs(self):
        return self.artifacts / "datasets" / "Dataset_Reward_generation_distill_token.pkl"

    @property
    def positive_rewards(self):
        return self.models / "item_token" / "reward_pos_item_token_mistral.npy"

    @property
    def negative_rewards(self):
        return self.models / "item_token" / "reward10_neg_item_token_mistral.npy"

    def inputs(self, split):
        """The same files are used by the input checker and training."""
        return {
            "items": self.data / "item_data.csv",
            "metadata": self.data / "item_metadata.csv",
            "train": self.sequence("train"),
            "evaluation": self.sequence(split),
            "states": self.states / "llm_states.npy",
            "next_states": self.states / "llm_next_states.npy",
            "positive_rewards": self.positive_rewards,
            "negative_rewards": self.negative_rewards,
            "actions": self.actions,
            "negatives": self.negatives,
        }


def dataset_parser(description):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument(
        "--dataset",
        type=dataset_name,
        required=True,
        help="Dataset directory name under the input and artifact roots.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data" / "external",
        help="Parent directory of the input datasets.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=ROOT / "artifacts",
        help="Parent directory of dataset-specific LE artifacts.",
    )
    return parser


def parse_dataset(parser, argv=None):
    args = parser.parse_args(argv)
    args.paths = DatasetPaths(args.dataset, args.data_root, args.artifact_root)
    return args


def leasr_parser(
    description="Train LEASR and test the best validation checkpoint.", *, checker=False
):
    parser = dataset_parser(description)
    parser.add_argument(
        "--sequence-dim",
        type=positive_int,
        default=DEFAULT_SEQUENCE_DIM,
        help="Width of the item embeddings and sequence encoder (default 64).",
    )
    parser.add_argument(
        "--state-dim",
        type=positive_int,
        default=DEFAULT_STATE_DIM,
        help="Width of each stored language model state (default 4096).",
    )
    parser.add_argument(
        "--projection-dim",
        type=positive_int,
        help="Output width of score_head1 (defaults to the stored state width).",
    )
    if checker:
        parser.add_argument(
            "--eval-split",
            choices=("val", "test"),
            default="val",
            help="Check this split alongside the training inputs.",
        )
    else:
        # Accept older invocations specifying val, but never select on the test split.
        parser.add_argument("--eval-split", choices=("val",), default="val", help=argparse.SUPPRESS)
        output = parser.add_mutually_exclusive_group()
        output.add_argument(
            "--run-dir",
            type=Path,
            help="New output directory. Defaults to a fresh run under the dataset's artifacts.",
        )
        output.add_argument(
            "--resume",
            type=Path,
            metavar="RUN_DIR",
            help="Continue an interrupted run from its latest complete checkpoint.",
        )
    return parser


def parse_leasr(parser=None, argv=None):
    args = parse_dataset(parser or leasr_parser(), argv)
    if args.projection_dim is None:
        args.projection_dim = args.state_dim
    return args


def check_state_shapes(current, following, rows, width):
    expected = (rows, width)
    for name, shape in (("llm_states", current), ("llm_next_states", following)):
        if tuple(shape) != expected:
            raise ValueError(f"{name}.npy has shape {tuple(shape)}, expected {expected}")
