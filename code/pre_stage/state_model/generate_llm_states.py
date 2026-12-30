"""Export current and next LM state matrices in training-row order."""

from preparation import load_item_tokens, stage_options

if __name__ == "__main__":
    args = stage_options("states", __doc__)

from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from language_model import attach_items, load_backbone
from utils import load_json


def history(row, key):
    length = row["len_" + key]
    return " ".join(f"ITEM_{item}" for item in row[key][:length])


@torch.no_grad()
def encode(model, tokenizer, texts, device):
    tokens = tokenizer(
        texts,
        padding="longest",
        max_length=250,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    ).to(device)
    tokens.pop("token_type_ids", None)
    hidden = model(**tokens, output_hidden_states=True).hidden_states[-1]
    return hidden[:, -1, :].float().cpu().numpy()


def export_states(args):
    paths = args.paths
    rows = load_json(paths.sequence("train"))
    if not rows:
        raise ValueError("The training split is empty.")
    item_count = len(pd.read_csv(paths.data / "item_data.csv"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_item_tokens(args.item_token_prefix, item_count, device)
    tokenizer, generator = load_backbone("mistral")
    width = generator.config.hidden_size
    attach_items(tokenizer, generator, items)
    model = PeftModel.from_pretrained(generator, str(args.adapter), is_trainable=False)
    model.eval()

    paths.states.mkdir(parents=True, exist_ok=True)
    shape = (len(rows), width)
    with TemporaryDirectory(dir=paths.states) as temp:
        outputs = {
            key: np.lib.format.open_memmap(
                Path(temp) / f"llm_{key}s.npy", mode="w+", dtype=np.float32, shape=shape
            )
            for key in ("state", "next_state")
        }
        for start in range(0, len(rows), 100):
            batch = rows[start : start + 100]
            for key, output in outputs.items():
                texts = [history(row, key) for row in batch]
                output[start : start + len(batch)] = encode(model, tokenizer, texts, device)
        for output in outputs.values():
            output.flush()
        for key in outputs:
            name = f"llm_{key}s.npy"
            (Path(temp) / name).replace(paths.states / name)


if __name__ == "__main__":
    export_states(args)
