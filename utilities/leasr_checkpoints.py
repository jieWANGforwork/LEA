"""Validation selection and recoverable LEASR checkpoints for a single run."""

import hashlib
import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

NETWORKS = ("sasRecSQN1", "sasRecSQN2")


def seed_all(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def random_state(device):
    # Store the NumPy array as integers so the whole file supports weights_only=True.
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "py": random.getstate(),
        "np": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_random_state(state, device):
    algorithm, keys, *rest = state["np"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *rest))
    random.setstate(state["py"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_digests(inputs):
    """Detect changed or reordered training and validation inputs when resuming."""
    digests = {}
    for name, path in inputs.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        digests[name] = digest.hexdigest()
    return digests


def open_run(options, spec):
    if options.resume is not None:
        root = options.resume
        if read_json(root / "settings.json") != spec:
            raise ValueError("The run settings, dataset or device differ from this checkpoint.")
        if (root / "test.json").exists():
            raise ValueError(f"This run already has a test result at {root / 'test.json'}.")
        return root
    if options.run_dir is None:
        parent = options.paths.artifacts / "leasr"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="run_", dir=parent))
    else:
        root = options.run_dir
        root.mkdir(parents=True, exist_ok=False)
    (root / "checkpoints").mkdir()
    write_json(root / "settings.json", spec)
    return root


def select_best(previous, rows):
    """Prefer an earlier step on ties, then Main at the same step."""
    candidates = list(rows)
    if previous is not None:
        candidates.append(previous["best"])
    if not all(math.isfinite(row["val_acc"]) for row in candidates):
        raise ValueError("Validation produced a non-finite score.")
    best = min(candidates, key=lambda row: (-row["val_acc"], row["step"], row["role"] == "Target"))
    stale = previous["stale"] + 1 if previous and best["step"] != rows[0]["step"] else 0
    return best, stale


def optimizer_steps(networks, head, optimizers):
    def count(optimizer, parameter):
        return int(optimizer.state.get(parameter, {}).get("step", 0))

    counts = [count(opt, net.dqn_fc1.weight) for opt, net in zip(optimizers[:2], networks)]
    return counts, count(optimizers[2], head.decoder.weight)


def checkpoint_path(root, step):
    return root / "checkpoints" / f"step_{step}"


def save_checkpoint(
    root, spec, networks, head, optimizers, rows, previous, step, pointer, loss, device
):
    out = checkpoint_path(root, step)
    relative = out.relative_to(root)
    rows = [
        dict(
            row,
            checkpoint=(relative / f"{row['network']}.pth").as_posix(),
            head=(relative / "score_head1.pth").as_posix(),
        )
        for row in rows
    ]
    best, stale = select_best(previous, rows)
    updates, head_updates = optimizer_steps(networks, head, optimizers)
    if sum(updates) != step or head_updates != step:
        raise RuntimeError(
            f"Unexpected Adam update counts at step {step}: {updates}, head={head_updates}"
        )
    n_batches = spec["batches_per_epoch"]
    next_epoch, next_batch = divmod(step, n_batches)
    record = {
        "step": step,
        "pointer": pointer,
        "updates": updates,
        "head_updates": head_updates,
        "batches_per_epoch": n_batches,
        "next_epoch": next_epoch,
        "next_batch": next_batch,
        "loss": float(loss),
        "validation": rows,
        "best": best,
        "stale": stale,
    }
    # Only complete checkpoints are visible to resume, even after an interrupted save.
    with tempfile.TemporaryDirectory(prefix=".saving_", dir=out.parent) as tmp:
        folder = Path(tmp)
        for name, model in zip(NETWORKS, networks):
            torch.save(model.state_dict(), folder / f"{name}.pth")
        torch.save(head.state_dict(), folder / "score_head1.pth")
        torch.save(
            {
                "spec": spec,
                "step": step,
                "adams": [opt.state_dict() for opt in optimizers],
                "rng": random_state(device),
            },
            folder / "training_state.pt",
        )
        write_json(folder / "record.json", record)
        folder.rename(out)

    # Keep all model weights, but only the latest and best need Adam and RNG state.
    if previous:
        expired = {previous["step"], previous["best"]["step"]} - {best["step"], step}
        for old_step in expired:
            (checkpoint_path(root, old_step) / "training_state.pt").unlink(missing_ok=True)
    return record


def load_weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def resume_latest(root, spec, networks, head, optimizers, device):
    records = (root / "checkpoints").glob("step_*/record.json")
    latest = max(records, key=lambda p: int(p.parent.name[5:]), default=None)
    if latest is None:
        raise ValueError("No completed checkpoint to resume.")
    record = read_json(latest)
    folder = latest.parent
    state = load_weights(folder / "training_state.pt")
    if state["spec"] != spec or state["step"] != record["step"] or len(state["adams"]) != 3:
        raise ValueError("Inconsistent training checkpoint.")
    for name, net in zip(NETWORKS, networks):
        net.load_state_dict(load_weights(folder / f"{name}.pth"))
    head.load_state_dict(load_weights(folder / "score_head1.pth"))
    for optimizer, saved in zip(optimizers, state["adams"]):
        optimizer.load_state_dict(saved)
    counts, head_updates = optimizer_steps(networks, head, optimizers)
    if (
        counts != record["updates"]
        or sum(counts) != record["step"]
        or head_updates != record["step"]
    ):
        raise ValueError("Inconsistent optimizer step counts in checkpoint.")
    restore_random_state(state["rng"], device)
    return record


def restore_best(root, chosen, networks, head):
    folder = checkpoint_path(root, chosen["step"])
    name = chosen["network"]
    model = networks[NETWORKS.index(name)]
    model.load_state_dict(load_weights(folder / f"{name}.pth"))
    head.load_state_dict(load_weights(folder / "score_head1.pth"))
    return model
