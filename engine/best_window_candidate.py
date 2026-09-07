"""
engine/best_window_candidate.py
"""

from utils.models import (
    WindowEvaluation,
    SegmentMetadata,
    MasterDatabase,
)

from engine.edlib_alignment import align_window
from engine.edlib_traceback import build_traceback
from engine.alignment_statistics import compute_alignment_statistics
from engine.candidate_scoring import score_candidate
from engine.sentence_window import (
    generate_sentence_windows,
)


def evaluate_window(
    segment: SegmentMetadata,
    database: MasterDatabase,
    window_start: int,
    padding: int,
) -> WindowEvaluation | None:
    """
    Evaluate every candidate sentence-window around `window_start` and
    return the best-scoring one.

    This is the SHORT-segment path exclusively (see engine/aligner.py's
    routing). It must not know about segment length or long/short
    classification at all -- that decision is made once, before this
    function is ever called.
    """

    windows = generate_sentence_windows(
        database,
        window_start,
    )


    segment_words = segment.canonical_words

    best = None

    for master_canonical_words, absolute_window_start in windows:

            


        alignment_result = align_window(
            segment_words,
            master_canonical_words,
        )

        if not alignment_result.is_valid:
            continue

        traceback = build_traceback(
            alignment_result,
            segment_words,
            master_canonical_words,
            absolute_window_start,
        )



        statistics = compute_alignment_statistics(
            traceback,
            segment,
            alignment_result,
            master_canonical_words,
            database,
            absolute_window_start
        )

        candidate_score = score_candidate(
            statistics,
        )

        evaluation = WindowEvaluation(
            window_start=absolute_window_start,
            traceback=traceback,
            statistics=statistics,
            candidate_score=candidate_score,
            alignment_result=alignment_result,
        )

        if (
            best is None
            or evaluation.candidate_score > best.candidate_score
        ):
            best = evaluation

    return best