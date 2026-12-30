"""Export the current and next states using the shared LE checkpoint."""

from preparation import require_new, stage_options

if __name__ == "__main__":
    args = stage_options("states", __doc__)

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from language_model import load_environment
from le_data import history, read_training


@torch.inference_mode()
def export_states(paths):
    outputs = {"state": "llm_states.npy", "next_state": "llm_next_states.npy"}
    require_new(*(paths.states / name for name in outputs.values()))
    rows, count = read_training(paths)
    le, _ = load_environment(paths, count)
    paths.states.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths.states) as tmp:
        for key, name in outputs.items():
            target = np.lib.format.open_memmap(
                Path(tmp) / name, mode="w+", dtype=np.float32, shape=(len(rows), le.width)
            )
            for start in range(0, len(rows), 100):
                batch = rows[start : start + 100]
                texts = [history(row, key) for row in batch]
                values = le.encode(texts).float().cpu().numpy()
                if values.shape != (len(batch), le.width) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key} vectors starting at row {start}.")
                target[start : start + len(batch)] = values
            target.flush()
            del target
        for name in outputs.values():
            (Path(tmp) / name).rename(paths.states / name)
    print(f"Saved {len(rows)} pairs of {le.width}-dimensional states to {paths.states}")


if __name__ == "__main__":
    export_states(args.paths)
