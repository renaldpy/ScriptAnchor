from utils.models import Candidate


WINDOW_SHIFTS = (
    -5,
    -4,
    -3,
    -2,
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
)


def generate_window_candidates(
    candidate: Candidate,
    database_word_count: int,
):
    """
    Generate nearby candidate starts.

    Candidate generation is approximate.
    Sliding windows allow Edlib to refine
    the exact location.
    """

    starts = []

    for shift in WINDOW_SHIFTS:

        start = candidate.start + shift

        if start < 0:
            continue

        if start >= database_word_count:
            continue

        starts.append(start)

    return starts