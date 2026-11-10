from utils.models import (
    Alignment,
    SegmentMetadata,
    MasterDatabase,
)


def refine_boundary(
    alignment: Alignment,
    segment: SegmentMetadata,
    database: MasterDatabase,
) -> tuple[int, int]:
    """
    Expand a verified anchor into the full segment boundaries: the master
    index of the first and of the last MATCH step in the traceback.
    Falls back to the anchor when the traceback has no MATCH.

    `segment` and `database` are unused; kept for signature compatibility.
    """

    matches = [
        step for step in (alignment.traceback or [])
        if step.operation == "MATCH"
    ]

    if not matches:
        return alignment.master_anchor, alignment.master_anchor

    first_master = matches[0].master_index
    last_master = matches[-1].master_index

    # Ensure bounds are well-formed
    if first_master > last_master:
        first_master = last_master

    return first_master, last_master
