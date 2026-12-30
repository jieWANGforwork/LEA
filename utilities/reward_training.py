"""LE objectives from Section 3.2. The two terms share a single adapter."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from language_model import LanguageEnvironment, MODEL
from le_data import input_signature, learning_examples, read_training
from preparation import load_item_tokens, require_new

EPOCHS = 10
LEARNING_RATE = 1e-5


def reward_loss(positive, negative):
    # Eq. 1: compare two actions for the same history.
    return -F.logsigmoid(positive - negative).mean()


def state_loss(states, actions):
    # Eq. 2: row i is a fixed history, column j is the j-th action in the batch.
    scores = states @ actions.T
    return -F.logsigmoid(scores.diag()[:, None] - scores).mean()


def joint_loss(le, batch):
    states = le.encode(batch["history"])
    actions = le.items[batch["action"].to(le.items.device)]
    sm = state_loss(states, actions)
    rm = reward_loss(le.reward(batch["positive"]), le.reward(batch["negative"]))
    return sm + rm


def train_joint(args):
    paths = args.paths
    output = paths.models / "le"
    require_new(output)
    rows, count = read_training(paths)
    examples = learning_examples(rows, count, args.domain, args.seed)
    prefix = paths.models / args.item_token_prefix
    settings = {
        "dataset": args.dataset,
        "domain": args.domain,
        "model": MODEL,
        "item_token_prefix": args.item_token_prefix.as_posix(),
        "input_sha256": input_signature(paths, prefix),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "subset_size": len(examples),
        "training_rows": len(rows),
    }
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    le = LanguageEnvironment(load_item_tokens(prefix, count, device))
    le.train()
    optimizer = torch.optim.Adam((p for p in le.parameters() if p.requires_grad), lr=LEARNING_RATE)
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True)
    print(f"Joint LE training on {len(examples)} of {len(rows)} training rows")
    for epoch in range(EPOCHS):
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = joint_loss(le, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite joint loss.")
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{EPOCHS}, last batch loss {loss.item():.6f}", flush=True)
    le.save(output, settings)
    print(f"Saved the shared adapter and reward head to {output}")
