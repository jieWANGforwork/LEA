"""Prompt the shared LE to select one of five candidates. No action training is required."""

from preparation import stage_options


if __name__ == "__main__":
    args = stage_options("actions", __doc__)
    from action_candidates import select_actions

    select_actions(args)
