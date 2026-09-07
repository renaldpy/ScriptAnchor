"""
engine/long_segment_evaluator.py

Long-segment counterpart to engine/best_window_candidate.py's
evaluate_window(). Instead of trying up to 3 sentence-bounded windows,
this evaluates ONE contiguous master window sized to the segment
itself plus padding, so a long segment is never artificially split
across sentence boundaries.

Reuses the same downstream machinery as the short path -- align_window
/ build_traceback / compute_alignment_statistics / score_candidate --
per Phase 6/14: both paths return a WindowEvaluation, so nothing
downstream of this needs to know which path ran.
"""

from utils.models import WindowEvaluation, SegmentMetadata, MasterDatabase

from engine.edlib_alignment import align_window
from engine.edlib_traceback import build_traceback
from engine.alignment_statistics import compute_alignment_statistics
from engine.candidate_scoring import score_candidate
from engine.long_segment_window import extract_contiguous_window


def evaluate_long_segment(
    segment: SegmentMetadata,
    database: MasterDatabase,
    master_start: int,
    padding: int,
) -> WindowEvaluation | None:
    """
    Evaluate a single candidate's contiguous master window.

    Returns None if Edlib could not construct a usable path for this
    window (e.g. master_start at or past the end of the master script,
    producing an empty window -- see engine/edlib_alignment.py's
    is_valid contract). The caller (engine/long_segment_verifier.py)
    is expected to move on to the next candidate, exactly as the
    sentence-window path already does for its own is_valid=False case.
    """

    segment_words = segment.canonical_words

    master_words, absolute_window_start = extract_contiguous_window(
        database,
        master_start,
        segment_length=len(segment_words),
        padding=padding,
    )

    alignment_result = align_window(
        segment_words,
        master_words,
    )

    if not alignment_result.is_valid:
        return None

    traceback = build_traceback(
        alignment_result,
        segment_words,
        master_words,
        absolute_window_start,
    )

    statistics = compute_alignment_statistics(
        traceback,
        segment,
        alignment_result,
        master_words,
        database,
        absolute_window_start
    )

    candidate_score = score_candidate(statistics)

    return WindowEvaluation(
        window_start=absolute_window_start,
        traceback=traceback,
        statistics=statistics,
        candidate_score=candidate_score,
        alignment_result=alignment_result,
    )