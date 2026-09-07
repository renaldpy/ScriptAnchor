"""
engine/candidate_selection.py

Decides which verified candidate wins, across the OUTER
candidate-generation loop in verify_candidates() /
verify_long_segment_candidates() 

i.e. across genuinely different
master-script positions (e.g. "artificial intelligence" appearing at
4 separate sentences), not across windows tried for the SAME candidate
(that's evaluate_window()'s own candidate_score comparison

Why this exists: several candidates can have IDENTICAL alignment
quality (matches/substitutions/insertions/deletions/WER all equal 

e.g. a short segment that matches perfectly no matter which of several
master sentences it lands in) while landing in master-script sentences
of very different length. A standalone sentence that's a complete
match for the segment should beat a perfect-but-partial match embedded
in a much longer sentence; AlignmentStatistics.coverage is exactly the
signal that distinguishes them.

Note on the quality signal used here: `confidence` (from
compute_confidence()), not `match_ratio`. compute_confidence()'s
internals weren't available to inspect, so this deliberately doesn't
assume match_ratio is representative of "alignment quality" on its
own -- confidence is the one number both verifiers already compute
and already compare (`if confidence <= best_confidence`), so using it
here keeps this a wrapper around an existing, already-trusted
comparison rather than a new assumption. If compute_confidence()
already factors in coverage somehow, this tie-break is a no-op in
practice (ties would already resolve the same way) -- worth
double-checking once compute_confidence()'s source is available.
"""

QUALITY_TOLERANCE = 0.02


def is_better_evaluation(
    candidate_confidence: float,
    candidate_statistics,
    best_confidence: float,
    best_statistics,
) -> bool:
    """
    True if the candidate should replace the current best.

    Confidence first: if the candidate is clearly better (beyond
    QUALITY_TOLERANCE), it wins outright regardless of coverage. If
    it's clearly worse, it loses outright. Only within QUALITY_TOLERANCE
    of the current best does coverage act as a tie-breaker -- so
    coverage can never override a genuinely better alignment, only
    choose between alignments that are already equivalent by
    confidence.

    `best_statistics` is None on the very first candidate evaluated
    (nothing to compare against yet) -- always accepted, matching the
    existing `best_confidence = -1.0` sentinel this replaces.
    """

    if best_statistics is None:
        return True

    if candidate_confidence > best_confidence + QUALITY_TOLERANCE:
        return True

    if candidate_confidence < best_confidence - QUALITY_TOLERANCE:
        return False

    # Within tolerance of each other -- let coverage decide.
    return candidate_statistics.coverage > best_statistics.coverage