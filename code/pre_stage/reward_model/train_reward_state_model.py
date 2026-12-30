"""Train a shared Mistral adapter with the state and reward losses."""

from preparation import stage_options


if __name__ == "__main__":
    args = stage_options("reward-state", __doc__)
    from reward_training import train_joint

    train_joint(args)
