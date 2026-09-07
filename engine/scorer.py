from rapidfuzz import fuzz

def score_alignment(
    segment_text: str,
    master_text: str,
) -> float:
    """
    Returns a similarity score between 0 and 100.

    Combines multiple RapidFuzz metrics into one score.
    """

    ratio = fuzz.ratio(
        segment_text,
        master_text
    )

    partial = fuzz.partial_ratio(
        segment_text,
        master_text
    )

    token_sort = fuzz.token_sort_ratio(
        segment_text,
        master_text
    )

    token_set = fuzz.token_set_ratio(
        segment_text,
        master_text
    )

    score = (

        0.20 * ratio +

        0.50 * partial +

        0.10 * token_sort +

        0.20 * token_set

    )

    return round(score, 3)

def explain_alignment(
    segment_text: str,
    master_text: str,
):

    ratio = fuzz.ratio(
        segment_text,
        master_text
    )

    partial = fuzz.partial_ratio(
        segment_text,
        master_text
    )

    token_sort = fuzz.token_sort_ratio(
        segment_text,
        master_text
    )

    token_set = fuzz.token_set_ratio(
        segment_text,
        master_text
    )

    return {

        "ratio": round(ratio,3),
        "partial": round(partial,3),
        "token_sort": round(token_sort,3),
        "token_set": round(token_set,3),

        "overall": round(
            ratio * 0.20 +
            partial * 0.50 +
            token_sort * 0.10 +
            token_set * 0.20,
            3
        )

    }