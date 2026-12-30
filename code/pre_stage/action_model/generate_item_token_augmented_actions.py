"""Select augmented actions among the teacher's five highest-scoring items."""

from preparation import stage_options


if __name__ == "__main__":
    args = stage_options("actions", __doc__)
    from action_candidates import select_actions

    select_actions(
        args,
        offset=0,
        verbalizers=["None", "First", "Second", "third", "▁fourth", "▁fifth"],
        max_length=100,
    )
