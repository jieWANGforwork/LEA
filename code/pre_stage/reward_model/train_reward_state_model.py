"""Train a Mistral adapter with joint state and reward objectives."""

from preparation import stage_options


def objective(lm, batch):
    import torch
    from torch.nn import functional as F
    from reward_training import pairwise_loss

    encoded = lm._tokenizer(
        batch["truth_sample"],
        padding="longest",
        max_length=100,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(lm.device)
    items = F.embedding(encoded["input_ids"][:, 0], lm.token_embds)
    history = lm.encode(batch["his_prompt"], 250, last_position=True)
    logits = torch.mm(lm.score_head1(history), items.transpose(1, 0))
    differences = logits.diag().view(-1, 1).expand_as(logits).T - logits
    state_loss = -torch.mean(F.logsigmoid(differences))
    return state_loss + pairwise_loss(lm, batch, 250, last_position=True)


if __name__ == "__main__":
    args = stage_options("reward-state", __doc__)
    from reward_training import train_reward

    train_reward(args, objective, family="mistral", joint=True)
