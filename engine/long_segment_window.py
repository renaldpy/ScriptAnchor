"""
engine/long_segment_window.py

Extracts a single contiguous window of master-script canonical words
around a candidate's start position, for long-segment alignment.

Deliberately narrow, per the architecture: this module only computes
WHICH slice of master_canonical_words to hand to Edlib. It does not
run Edlib, compute statistics/confidence, generate candidates, or know
about sentences at all.
"""

from utils.models import MasterDatabase


def extract_contiguous_window(
    database: MasterDatabase,
    master_start: int,
    segment_length: int,
    padding: int,
) -> tuple[list[str], int]:
    """
    Returns (canonical_words, absolute_start) for a contiguous master
    window of length up to `segment_length + padding`, starting
    exactly at `master_start` -- never snapped to a sentence boundary,
    which is the entire reason this path exists (see Test 3 in the
    accompanying analysis).

    Padding is applied to the right only, for this initial
    implementation: Edlib's HW mode already tolerates the query
    (segment) starting anywhere inside a wider target window, so
    right-padding's job is to give room for the segment to run *long*
    relative to master_start (extra transcribed words, insertions) --
    not to compensate for master_start being off to the left.

    Clamped to the master script's actual bounds: a candidate near the
    very end of the master script gets a shorter-than-requested window
    rather than an IndexError, and a negative master_start (shouldn't
    happen, but candidate generation isn't in this module's control)
    is clamped to 0 rather than wrapping or raising.
    """

    total_words = len(database.canonical_words)

    start = max(0, master_start)
    end = min(total_words, start + segment_length + padding)  # exclusive

    return database.canonical_words[start:end], start