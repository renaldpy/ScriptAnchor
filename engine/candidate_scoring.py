from utils.models import AlignmentStatistics


def score_candidate(
    statistics: AlignmentStatistics,
) -> float:
    """
    Scores a candidate alignment.

    Higher is better.

    This score is ONLY used for ranking candidate windows.
    """

    total = (
        statistics.matches
        + statistics.substitutions
        + statistics.insertions
        + statistics.deletions
        
    )

    if total == 0:
        return float("-inf")

    # --------------------------------------------------
    # Base alignment score
    # --------------------------------------------------

    match_score = (
        statistics.matches
        - statistics.substitutions
        - statistics.insertions
        - statistics.deletions
    )

    # --------------------------------------------------
    # Exact-match quality
    # --------------------------------------------------

    quality_bonus = (
        statistics.match_ratio
        * 4.0
    )

    # --------------------------------------------------
    # Segment coverage
    # --------------------------------------------------

    coverage_bonus = (
        statistics.coverage
        * 3.0
    )

    # --------------------------------------------------
    # Reward long uninterrupted runs
    # --------------------------------------------------

    continuity_bonus = (
        statistics.longest_match_run
        / statistics.total_segment_words
    ) * 6.0

    # --------------------------------------------------
    # Compact alignments are preferred
    # --------------------------------------------------

    compactness_bonus = (
        statistics.window_compactness
        * 2.0
    )

    # --------------------------------------------------
    # Penalize edits
    # --------------------------------------------------

    error_penalty = (
        statistics.word_error_rate
        * 4.0
    )

    # --------------------------------------------------
    # Penalize unused context
    # --------------------------------------------------

    if statistics.window_length > 0:

        context_penalty = (
            statistics.unused_left
            + statistics.unused_right
        ) / statistics.window_length

    else:

        context_penalty = 0.0

    # --------------------------------------------------
    # Unknown-word penalty
    # --------------------------------------------------

    unknown_penalty = (
        statistics.unknown
        * 0.25
    )

    # --------------------------------------------------
    # Final score
    # --------------------------------------------------

    score = (

        match_score

        + quality_bonus

        + coverage_bonus

        + continuity_bonus

        + compactness_bonus

        - error_penalty

        - context_penalty

        - unknown_penalty

    )

    return score