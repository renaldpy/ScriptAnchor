from utils.models import (
    Alignment,
    Candidate,
    MasterDatabase,
    SegmentMetadata,
)

from engine.best_window_candidate import evaluate_window
from engine.sliding_window import generate_window_candidates
from engine.anchors import extract_anchors
from engine.confidence import compute_confidence
from engine.candidate_selection import is_better_evaluation


def verify_candidates(
    segment: SegmentMetadata,
    candidates: list[Candidate],
    database: MasterDatabase,
) -> tuple[Alignment | None, list[float]]:

    if not candidates:
        return None, []

    best_alignment = None
    best_confidence = -1.0
    best_statistics = None
    alternative_confidences = []

    segment_length = len(segment.word_ids)

    padding = max(
        5,
        int(segment_length * 0.30),
    )

    for candidate in candidates:

        starts = generate_window_candidates(
            candidate,
            database.word_count,
        )

        best = None
        visited = set()

        for start in starts:

            if start in visited:
                continue

            visited.add(start)

            evaluation = evaluate_window(
                segment=segment,
                database=database,
                window_start=start,
                padding=padding,
            )

            if evaluation is None:
                # This start produced no usable alignment for any of
                # its sentence windows (see evaluate_window's own
                # None contract). Nothing to compare -- move on to
                # the next start rather than dereference None.
                continue

            if (
                best is None
                or evaluation.candidate_score > best.candidate_score
            ):
                best = evaluation

        if best is None:
            continue

        anchors = extract_anchors(
            best.traceback,
            database,
        )

        confidence = compute_confidence(
            best.statistics,
            anchors,
        )

        alternative_confidences.append(confidence)

        if not is_better_evaluation(
            confidence, best.statistics,
            best_confidence, best_statistics,
        ):
            continue

        best_confidence = confidence
        best_statistics = best.statistics

        if anchors:

            best_anchor = max(
                anchors,
                key=lambda a: a.score,
            )

            master_anchor = best_anchor.master_index
            segment_anchor = best_anchor.segment_index

        else:

            master_anchor = best.window_start
            segment_anchor = 0

        best_alignment = Alignment(

            segment_id=segment.id,

            candidate=candidate,

            similarity=confidence,

            anchors=anchors,

            traceback=best.traceback,

            statistics=best.statistics,

            master_anchor=master_anchor,

            segment_anchor=segment_anchor,

            verified_words=best.statistics.matches,

        )

    return best_alignment, alternative_confidences