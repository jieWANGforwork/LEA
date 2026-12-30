"""Fit one token vector per catalog item from its metadata."""

from preparation import ITEM_LR, ITEM_PREFIX, ITEM_STEPS, require_new, stage_options

if __name__ == "__main__":
    args = stage_options("items", __doc__)

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from language_model import load_backbone

from utils import load_item_metadata


def build_item_tokens(args):
    paths = args.paths
    output = paths.models / ITEM_PREFIX.parent
    require_new(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    metadata = pd.read_pickle(paths.data / "item_metadata.pkl").sort_values("item_idx")
    item_count = len(pd.read_csv(paths.data / "item_data.csv"))
    if not item_count or metadata["item_idx"].tolist() != list(range(item_count)):
        raise ValueError("Expected one metadata row per consecutive zero-based item ID.")
    loader = DataLoader(load_item_metadata(metadata), batch_size=120, shuffle=False)
    with TemporaryDirectory(dir=output.parent) as tmp:
        fit_items(loader, Path(tmp))
        Path(tmp).rename(output)


def fit_items(loader, output):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, lm = load_backbone(torch_dtype=torch.float16)
    config = lm.config
    lm.requires_grad_(False).eval()
    token_embds = lm.get_input_embeddings().weight
    criterion = nn.CrossEntropyLoss()

    for batch_idx, batch in enumerate(tqdm(loader)):
        bs = len(batch["item_idx"])
        item_token = torch.empty((bs, config.hidden_size), device=device)
        nn.init.normal_(item_token, 0, 0.01)
        item_token = nn.Parameter(item_token)
        optimizer = torch.optim.AdamW([item_token], lr=ITEM_LR, weight_decay=0.001)
        encoded = tokenizer(
            batch["text"],
            padding="longest",
            max_length=30,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(device)
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        labels = labels[:, 1:].contiguous().view(-1)
        encoded.pop("token_type_ids", None)
        embeddings = F.embedding(encoded.pop("input_ids"), token_embds)

        for _ in range(ITEM_STEPS):
            optimizer.zero_grad()
            tokens = embeddings.clone()
            tokens[:, 0, :] = item_token
            logits = lm(inputs_embeds=tokens, **encoded).logits[:, :-1, :].contiguous()
            loss = criterion(logits.view(-1, config.vocab_size).float(), labels)
            loss.backward()
            optimizer.step()
        if not torch.isfinite(item_token).all():
            raise FloatingPointError(f"Non-finite item vectors in shard {batch_idx}")
        torch.save(item_token.detach().cpu(), output / f"{ITEM_PREFIX.name}_{batch_idx}.pth")


if __name__ == "__main__":
    build_item_tokens(args)
