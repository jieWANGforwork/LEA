"""Train the Mistral reward model and report the auxiliary cosine loss."""

from preparation import stage_options


def objective(lm, batch):
    import torch
    from reward_training import pairwise_loss

    def l2norm(x):
        norm = torch.pow(x, 2).sum(dim=-1, keepdim=True).sqrt() + 1e-12
        return torch.div(x, norm)

    history = lm.encode(batch["his_prompt"], 100)
    encoded = lm._tokenizer(
        batch["truth_sample"],
        padding="longest",
        max_length=150,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    ).to(lm.device)
    items = lm._generator.base_model.model.model.embed_tokens(encoded["input_ids"][:, 1])
    scores = torch.mm(l2norm(history), l2norm(items).transpose(1, 0))
    labels = torch.arange(len(history)).to(lm.device)
    auxiliary = torch.nn.functional.cross_entropy(scores, labels)
    print(f"Cosine loss {auxiliary.item():.6f}")
    return pairwise_loss(lm, batch, 150)


if __name__ == "__main__":
    args = stage_options("reward", __doc__)
    from reward_training import train_reward

    train_reward(args, objective, family="mistral", padding_side="right")
