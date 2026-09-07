from utils.models import AlignmentStatistics


MATCH_WEIGHT = 0.35
ANCHOR_WEIGHT = 0.35
WER_WEIGHT = 0.30

UNKNOWN_PENALTY = 0.02


def compute_confidence(
    stats: AlignmentStatistics,
    anchors: list
) -> float:
    match_component = stats.match_ratio

    total_anchor_score = sum(a.score for a in anchors)
    expected_base_score = max(stats.total_segment_words, 1)
    anchor_component = total_anchor_score / expected_base_score
    anchor_component = min(1.0, anchor_component)

    wer_component = max(0.0, 1.0 - stats.word_error_rate)

    confidence = (
        MATCH_WEIGHT * match_component
        + ANCHOR_WEIGHT * anchor_component
        + WER_WEIGHT * wer_component
    )

    confidence -= (
        stats.unknown
        * UNKNOWN_PENALTY
    )

    confidence = max(
        0.0,
        min(1.0, confidence)
    )

    return round(confidence, 4)