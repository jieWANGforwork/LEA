#!/usr/bin/env python3
"""Validate the organized LEA Industry project layout.

This check is intentionally lightweight enough to run before experiments. It
verifies the public project structure, active Industry data/artifact dimensions,
and Python syntax without loading the very large legacy state pickle into memory.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


errors: list[str] = []
warnings: list[str] = []


def root_path(relative_path: str) -> Path:
    return ROOT / relative_path


def format_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def require_exists(relative_path: str, description: str, *, require_symlink: bool = False) -> Path:
    path = root_path(relative_path)
    if not path.exists():
        errors.append(f"Missing {description}: {relative_path}")
        return path
    if require_symlink and not path.is_symlink():
        warnings.append(f"{relative_path} exists but is not a symlink")
    if path.is_symlink() and not path.resolve().exists():
        errors.append(f"Broken symlink for {description}: {relative_path} -> {path.resolve()}")
    return path


def warn_if_missing(relative_path: str, message: str) -> None:
    if not root_path(relative_path).exists():
        warnings.append(message)


def check_json_length(relative_path: str, expected_length: int) -> None:
    path = require_exists(relative_path, "JSON sequence file")
    if not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:  # pragma: no cover - diagnostic path
        errors.append(f"Could not read {relative_path}: {exc}")
        return
    actual_length = len(data)
    if actual_length != expected_length:
        errors.append(f"{relative_path} length {actual_length}, expected {expected_length}")


def check_npy_shape(relative_path: str, expected_shape: tuple[int, ...]) -> None:
    path = require_exists(relative_path, "NumPy artifact")
    if not path.exists():
        return
    try:
        array = np.load(path, mmap_mode="r")
    except Exception as exc:  # pragma: no cover - diagnostic path
        errors.append(f"Could not load {relative_path}: {exc}")
        return
    if tuple(array.shape) != expected_shape:
        errors.append(f"{relative_path} shape {tuple(array.shape)}, expected {expected_shape}")


def check_csv_shape(relative_path: str, expected_shape: tuple[int, int]) -> None:
    path = require_exists(relative_path, "CSV artifact")
    if not path.exists():
        return
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - diagnostic path
        errors.append(f"Could not read {relative_path}: {exc}")
        return
    if tuple(frame.shape) != expected_shape:
        errors.append(f"{relative_path} shape {tuple(frame.shape)}, expected {expected_shape}")


def check_pickle_shape(
    relative_path: str,
    expected_shape: tuple[int, int],
    *,
    required_columns: set[str] | None = None,
) -> None:
    path = require_exists(relative_path, "pickle artifact")
    if not path.exists():
        return
    try:
        frame = pd.read_pickle(path)
    except Exception as exc:  # pragma: no cover - diagnostic path
        errors.append(f"Could not read {relative_path}: {exc}")
        return
    if tuple(frame.shape) != expected_shape:
        errors.append(f"{relative_path} shape {tuple(frame.shape)}, expected {expected_shape}")
    if required_columns:
        missing = sorted(required_columns.difference(frame.columns))
        if missing:
            errors.append(f"{relative_path} missing columns: {missing}")


def check_python_syntax() -> None:
    python_roots = [
        root_path("code"),
        root_path("utilities"),
        root_path("scripts"),
    ]
    checked = 0
    for base in python_roots:
        for path in sorted(base.rglob("*.py")):
            try:
                source = path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(path))
            except SyntaxError as exc:
                errors.append(f"Syntax error in {format_path(path)}:{exc.lineno}: {exc.msg}")
            except UnicodeDecodeError as exc:
                errors.append(f"Could not decode {format_path(path)}: {exc}")
            checked += 1
    print(f"Python syntax files checked: {checked}")


def check_public_language() -> None:
    scanned_roots = [
        root_path("README.md"),
        root_path("config"),
        root_path("docs"),
        root_path("report"),
        root_path("scripts"),
        root_path("code"),
        root_path("utilities"),
    ]
    checked = 0
    for root in scanned_roots:
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in paths:
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".md", ".py", ".yaml", ".yml", ".sh", ".txt"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            checked += 1
            if any("\u4e00" <= char <= "\u9fff" for char in text):
                errors.append(f"Non-English Han characters found in {format_path(path)}")
    print(f"Public text files checked for English-only content: {checked}")


def check_legacy_test_state_reads_are_optional() -> None:
    direct_read_pattern = re.compile(
        r"^\s+llm_state_test_data\s*=\s*pd\.read_pickle\('artifacts/states/LLM_State_test_data\.pkl'\)"
    )
    offenders: list[str] = []
    for base in [root_path("code"), root_path("utilities")]:
        for path in sorted(base.rglob("*.py")):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for line_number, line in enumerate(lines, start=1):
                if direct_read_pattern.match(line):
                    offenders.append(f"{format_path(path)}:{line_number}")
    if offenders:
        errors.append(
            "Unprotected legacy LLM_State_test_data.pkl reads remain: "
            + ", ".join(offenders)
        )
    else:
        print("Legacy test-state cache reads checked: optional fallback only")


def main() -> int:
    required_directories = [
        "code/pre_stage",
        "code/formal_training",
        "config",
        "data",
        "artifacts",
        "results",
        "report",
        "paper",
        "utilities",
        "scripts",
        "docs",
    ]
    for directory in required_directories:
        require_exists(directory, "required project directory")

    required_files = [
        "README.md",
        "requirements.txt",
        "config/industry_default.yaml",
        "config/paths.example.yaml",
        "config/server_paths.yaml",
        "scripts/run_python.sh",
        "docs/DATA_AND_ARTIFACT_MANIFEST.md",
        "docs/TRAINING_AND_INFERENCE.md",
        "docs/SCRIPT_REFERENCE.md",
        "docs/source_mapping/SOURCE_MAPPING.md",
        "paper/SIGIR24.pdf",
    ]
    for file_path in required_files:
        require_exists(file_path, "required project file")

    check_json_length("data/external/Industry/Industry_train_data_sequence10_id_title.json", 48555)
    check_json_length("data/external/Industry/Industry_test_data_sequence10_id_title.json", 6052)
    check_json_length("data/external/Industry/Industry_val_data_sequence10_id_title.json", 6330)

    require_exists("data/external/Industry/item_data.csv", "item id table")
    require_exists("data/external/Industry/item_metadata.csv", "item metadata CSV")
    check_pickle_shape(
        "data/external/Industry/item_metadata.pkl",
        (5184, 22),
        required_columns={"title", "track_name"},
    )

    check_npy_shape("artifacts/states/llm_states.npy", (48555, 4096))
    check_npy_shape("artifacts/states/llm_next_states.npy", (48555, 4096))
    check_npy_shape("artifacts/models/Industry/item_token/reward_pos_item_token_mistral.npy", (48555, 1))
    check_npy_shape("artifacts/models/Industry/item_token/reward10_neg_item_token_mistral.npy", (485550, 1))
    check_csv_shape("artifacts/actions/pos_sample_distill_item_tokenIndustry_llama2_0.csv", (48555, 3))
    check_pickle_shape(
        "artifacts/datasets/RM_dist_item_token_llama_neg_samples20.pkl",
        (971100, 5),
        required_columns={"action_sample"},
    )
    check_pickle_shape(
        "artifacts/prompts/prompt_item_token_state_tokens.pkl",
        (48555, 20),
        required_columns={"his_prompt", "state_tokens", "next_state_tokens"},
    )

    require_exists("artifacts/states/LLM_State_train_data.pkl", "legacy train state cache", require_symlink=True)
    require_exists("artifacts/rewards/Dataset_Reward_generation_distill_token.pkl", "legacy token reward cache", require_symlink=True)
    require_exists("artifacts/rewards/Dataset_Reward_generation_distill.pkl", "legacy full reward cache", require_symlink=True)
    require_exists("artifacts/rewards/Dataset_Reward_generation_distill_token.csv", "legacy reward CSV cache", require_symlink=True)
    require_exists("artifacts/models/llm/mistral", "local Mistral model path", require_symlink=True)
    require_exists("artifacts/models/llm/llama2", "local LLaMA-2 model path", require_symlink=True)

    warn_if_missing(
        "artifacts/states/LLM_State_test_data.pkl",
        "Optional Industry LLM_State_test_data.pkl is absent; cleaned scripts fall back to None for this legacy test-state cache.",
    )

    check_python_syntax()
    check_public_language()
    check_legacy_test_state_reads_are_optional()

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"- {warning}")

    if errors:
        print("\nValidation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("\nValidation passed: active Industry data, artifacts, docs, and Python syntax are consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
