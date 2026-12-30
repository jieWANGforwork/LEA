"""Train a Llama 2 adapter and a pairwise reward head."""

from functools import partial

from preparation import stage_options


if __name__ == "__main__":
    args = stage_options("reward", __doc__)
    from reward_training import pairwise_loss, train_reward

    train_reward(args, partial(pairwise_loss, max_length=150), family="llama2")
