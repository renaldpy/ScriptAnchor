from utils.models import MasterDatabase


# ==========================================================
# Window Bounds
# ==========================================================

def compute_window_bounds(
    database: MasterDatabase,
    start: int,
    segment_length: int,
    padding: int = 10,
) -> tuple[int, int]:
    """
    Computes the [begin:end) indices of a verification window.
    """

    begin = max(
        0,
        start - padding,
    )

    end = min(
        database.word_count,
        start + segment_length + padding,
    )

    return begin, end


# ==========================================================
# Original Word IDs
# ==========================================================

def extract_window_ids(
    database: MasterDatabase,
    start: int,
    segment_length: int,
    padding: int = 10,
) -> tuple[list[int], int]:
    """
    Returns a window of master word IDs together with its
    absolute starting position.
    """

    begin, end = compute_window_bounds(
        database,
        start,
        segment_length,
        padding,
    )

    return (
        database.master_word_ids[begin:end],
        begin,
    )



# ==========================================================
# Canonical Master Words
# ==========================================================

def extract_window_words(
    database: MasterDatabase,
    start: int,
    segment_length: int,
    padding: int = 10,
) -> tuple[list[str], int]:
    """
    Returns a window of canonical master words together with its
    absolute starting position.
    """

    begin, end = compute_window_bounds(
        database,
        start,
        segment_length,
        padding,
    )

    return (
        database.master_canonical_words[begin:end],
        begin,
    )