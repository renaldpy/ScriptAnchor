"""
engine/long_segment_verifier.py

Long-segment counterpart to engine/verifier.py's verify_candidates().
Structurally mirrors it deliberately closely -- same anchor
extraction, same confidence computation, same Alignment construction
-- so the rest of the pipeline is unaffected by which path ran (Phase
6). The only real difference is HOW each candidate is evaluated: one
contiguous window per candidate (evaluate_long_segment) rather than
several sentence windows across several sliding-window start
positions per candidate.

Note on padding: this reuses the exact `max(5, int(segment_length *
0.30))` formula verifier.py already computes, for consistency between
the two paths -- not duplicated into a shared helper, since it's a
single line used in exactly two places; see the accompanying analysis
for the reasoning.

Note on why there's no sliding-window search here (unlike
verifier.py's `generate_window_candidates` loop): Edlib's HW mode
already tolerates the segment starting anywhere inside a wider target
window, and the long-segment window is already generously padded (see
long_segment_window.py) -- so the slack that sliding multiple starts
provides for the (narrow) sentence-window path is provided here by the
window's own size instead. If long-segment alignment quality turns out
to be sensitive to `candidate.start` being off by a word or two, that's
a padding/left-padding question (see "Suggested improvements"), not a
reason to reintroduce a sliding search.
"""


from utils.models import (
    Alignment,
    Candidate,
    MasterDatabase,
    SegmentMetadata,
)
 
from engine.long_segment_evaluator import evaluate_long_segment
from engine.anchors import extract_anchors
from engine.confidence import compute_confidence
from engine.candidate_selection import is_better_evaluation
 
 
def verify_long_segment_candidates(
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
 
        evaluation = evaluate_long_segment(
            segment=segment,
            database=database,
            master_start=candidate.start,
            padding=padding,
        )
 
        if evaluation is None:
            continue
 
        anchors = extract_anchors(
            evaluation.traceback,
            database,
        )
 
        confidence = compute_confidence(
            evaluation.statistics,
            anchors,
        )
 
        alternative_confidences.append(confidence)
 
        if not is_better_evaluation(
            confidence, evaluation.statistics,
            best_confidence, best_statistics,
        ):
            continue
 
        best_confidence = confidence
        best_statistics = evaluation.statistics
 
        if anchors:
 
            best_anchor = max(
                anchors,
                key=lambda a: a.score,
            )
 
            master_anchor = best_anchor.master_index
            segment_anchor = best_anchor.segment_index
 
        else:
 
            master_anchor = evaluation.window_start
            segment_anchor = 0
 
        best_alignment = Alignment(
 
            segment_id=segment.id,
 
            candidate=candidate,
 
            similarity=confidence,
 
            anchors=anchors,
 
            traceback=evaluation.traceback,
 
            statistics=evaluation.statistics,
 
            master_anchor=master_anchor,
 
            segment_anchor=segment_anchor,
 
            verified_words=evaluation.statistics.matches,
 
        )
 
    return best_alignment, alternative_confidences
 