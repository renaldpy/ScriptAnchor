from engine.number_normalizer import expand_numbers


def normalize_tokens(
    words: list[str],
) -> list[str]:
    """
    Normalize a list of tokens.

    Examples
    --------

    Input:
    [
        "according",
        "to",
        "twenty",
        "six",
        "percent"
    ]


    Output:
    [
        "according",
        "to",
        "26"
        "percent"
    ]
    """

    return expand_numbers(words)