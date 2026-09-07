from utils.models import (
    Alignment,
    MasterDatabase,
)


def estimate_window(
    alignment: Alignment,
    database: MasterDatabase,
    padding: int = 20,
) -> tuple[int, int]:
    """
    Estimate a local search window around the verified alignment.

    Returns
    -------
    (window_start, window_end)
    """

    anchor = alignment.master_anchor

    start = max(0, anchor - padding)

    end = min(
        database.word_count - 1,
        anchor + padding,
    )

    return start, end