"""Select augmented actions from a five-item window below the top 22 teacher scores."""

from preparation import stage_options


if __name__ == "__main__":
    args = stage_options("actions", __doc__)
    from action_candidates import select_actions

    select_actions(args, offset=22, verbalizers=["None", "a", "b", "c", "d", "e"], max_length=250)
