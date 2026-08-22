import argparse
from pathlib import Path

import pandas as pd


def merge_augmented_action_files(left_path: Path, right_path: Path, output_path: Path) -> None:
    left = pd.read_csv(left_path)
    right = pd.read_csv(right_path)
    merged = pd.concat([left, right], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"Saved {len(merged)} augmented action rows to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge two generated positive-action CSV files into one action augmentation file."
    )
    parser.add_argument("--left", required=True, type=Path, help="First generated action CSV file.")
    parser.add_argument("--right", required=True, type=Path, help="Second generated action CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Merged output CSV file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    merge_augmented_action_files(args.left, args.right, args.output)
