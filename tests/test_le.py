"""Offline LE checks with synthetic scores. No model downloads or training."""

import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("utilities", "scripts", "code/pre_stage/reward_model", "code/pre_stage/state_model"):
    sys.path.insert(0, str(ROOT / folder))

import action_candidates
import generate_llm_states
import generate_reward_values
from language_model import last_hidden
from le_data import action_prompt, history, label_ids, learning_examples, read_candidates
from lea_config import DatasetPaths
from preparation import stage_options
from reward_training import joint_loss, reward_loss, state_loss
from validate_project import validate_inputs


def example(i):
    return {
        "state": [i] + [32] * 9,
        "len_state": 1,
        "next_state": [i, i + 1] + [32] * 8,
        "len_next_state": 2,
        "action": i + 1,
        "is_done": False,
        "state_name": [["x"]],
        "next_state_name": [["x", "y"]],
        "action_name": ["y"],
    }


class Objectives(unittest.TestCase):
    def test_one_environment_for_both_losses(self):
        le = Mock(items=torch.eye(2))
        le.encode.return_value = torch.tensor([[4.0, 0.0], [2.0, 3.0]])
        scores = (torch.tensor([3.0, 1.0]), torch.tensor([-1.0, 2.0]))
        le.reward.side_effect = scores
        batch = {
            "history": ["ITEM_1", "ITEM_0"],
            "action": torch.tensor([1, 0]),
            "positive": ["p1", "p2"],
            "negative": ["n1", "n2"],
        }
        actual = joint_loss(le, batch)
        expected = state_loss(le.encode.return_value, le.items[[1, 0]]) + reward_loss(*scores)
        torch.testing.assert_close(actual, expected)
        le.encode.assert_called_once_with(batch["history"])
        self.assertEqual(
            [c.args[0] for c in le.reward.call_args_list], [batch["positive"], batch["negative"]]
        )

    def test_contrastive_axis(self):
        # The two histories have different positive scores (2 and 5).
        states = torch.tensor([[2.0, 1.0], [-1.0, 5.0]])
        loss = state_loss(states, torch.eye(2))
        expected = sum(math.log1p(math.exp(-d)) for d in [0, 1, 6, 0]) / 4
        self.assertAlmostEqual(loss.item(), expected, places=6)
        rm = reward_loss(torch.tensor([2.0, 3.0]), torch.tensor([1.0, 5.0]))
        expected = sum(math.log1p(math.exp(-d)) for d in [1, -2]) / 2
        self.assertAlmostEqual(rm.item(), expected, places=6)

    def test_last_non_padding_state(self):
        hidden = torch.tensor([[[3], [4], [0]], [[0], [7], [8]]])
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        self.assertEqual(last_hidden(hidden, mask).tolist(), [[4], [8]])

    def test_same_subset_for_both_losses(self):
        rows = [example(i % 20) for i in range(100)]
        selected = learning_examples(rows, 32, "Books", 777)
        self.assertEqual(len(selected), 10)
        self.assertEqual(selected, learning_examples(rows, 32, "Books", 777))
        for record in selected:
            self.assertIn(record["history"], record["positive"])
            self.assertIn(record["history"], record["negative"])
            self.assertNotEqual(record["positive"], record["negative"])


class OfflineFiles(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.paths = paths = DatasetPaths("Books", root / "inputs", root / "artifacts")
        paths.data.mkdir(parents=True)
        paths.models.mkdir(parents=True)
        items = pd.DataFrame({"item_idx": range(32)})
        for table in ["item_data.csv", "item_metadata.csv"]:
            items.to_csv(paths.data / table, index=False)
        self.rows = [example(i) for i in range(23)]
        paths.sequence("train").write_text(json.dumps(self.rows))
        paths.sequence("val").write_text(json.dumps(self.rows[:2]))
        self.top = [
            {"row_index": i, "state": r["state"], "candidates": [4, 3, 0, 7, 2]}
            for i, r in enumerate(self.rows)
        ]
        self.source = paths.data / "top5.json"
        self.source.write_text(json.dumps(self.top))
        self.args = stage_options(
            "actions",
            "prompt",
            [
                "--dataset",
                "Books",
                "--data-root",
                str(paths.data_root),
                "--artifact-root",
                str(paths.artifact_root),
                "--candidates",
                "top5.json",
            ],
        )

    def test_bad_candidates_and_labels(self):
        for ids in ([1, 1, 2, 3, 4], [0, 1, 2, 3, 32], [0, 1, 2]):
            self.top[0]["candidates"] = ids
            self.source.write_text(json.dumps(self.top))
            with self.assertRaises(ValueError):
                read_candidates(self.source, self.rows, 32)
        self.source.write_text(json.dumps(self.top[::-1]))
        with self.assertRaises(ValueError):
            read_candidates(self.source, self.rows, 32)
        tokenizer = Mock(all_special_ids=[0])
        tokenizer.encode.side_effect = [[1], [1, 0]]
        with self.assertRaises(ValueError):
            label_ids(tokenizer)

    def test_prompt_uses_no_next_item_label(self):
        candidates = self.top[0]["candidates"]
        original = action_prompt(self.rows[0], candidates, "Books")
        other = dict(self.rows[0], action=17, next_state=[0, 17] + [32] * 8)
        self.assertEqual(original, action_prompt(other, candidates, "Books"))
        self.assertEqual(re.findall(r"ITEM_(\d+)", original), ["0", "4", "3", "0", "7", "2"])

    def test_export_and_alignment(self):
        paths = self.paths
        le = Mock(width=2)
        le.tokenizer.all_special_ids = [0]
        le.tokenizer.encode.side_effect = [[1]] + [[1, i] for i in range(2, 7)]
        le.choose.side_effect = lambda prompts, labels: [1] * len(prompts)
        le.encode.side_effect = lambda texts: torch.tensor([[len(t), 1] for t in texts])

        # Encode the history and candidate in a fake score to reveal any permutation.
        def score(prompts):
            ids = [[int(i) for i in re.findall(r"ITEM_(\d+)", p)] for p in prompts]
            return torch.tensor([100 * first + second for first, second in ids])

        le.reward.side_effect = score
        shared = (le, {"domain": "Books", "seed": 777})
        with patch.object(generate_llm_states, "load_environment", return_value=shared):
            generate_llm_states.export_states(paths)
        with patch.object(generate_reward_values, "load_environment", return_value=shared):
            generate_reward_values.export_rewards(paths)
            with self.assertRaises(FileExistsError):
                generate_reward_values.export_rewards(paths)
        with patch.object(action_candidates, "load_environment", return_value=shared), patch.object(
            action_candidates, "rank_candidates", side_effect=AssertionError
        ):
            action_candidates.select_actions(self.args)

        inputs = paths.inputs("val")
        validate_inputs(inputs, 2)
        self.assertFalse(paths.sequence("test").exists())
        for key in ("state", "next_state"):
            self.assertEqual(
                np.load(inputs[key + "s"])[:, 0].tolist(), [len(history(r, key)) for r in self.rows]
            )
        actions = pd.read_csv(paths.actions)
        self.assertEqual(actions["predict"].tolist(), [3] * len(self.rows))
        self.assertEqual(le.choose.call_count, 2)
        ids = pd.read_pickle(paths.negatives)
        groups = ids["action_sample"].to_numpy().reshape(-1, 20)
        history_ids = np.arange(len(self.rows))[:, None]
        np.testing.assert_array_equal(np.load(paths.positive_rewards), 101 * history_ids + 1)
        np.testing.assert_array_equal(
            np.load(paths.negative_rewards), 100 * history_ids + groups[:, :10]
        )
        ids.iloc[::-1].to_pickle(paths.negatives)
        with self.assertRaises(ValueError):
            validate_inputs(inputs, 2)


if __name__ == "__main__":
    unittest.main()
