# ==========================================================
# Stage 3
# ==========================================================

def expand_hyphenated(
    tokens: list[str],
) -> list[str]:
    """
    Split hyphenated compounds.

    second-place
        -> second place

    real-time
        -> real time
    """

    expanded = []

    for token in tokens:

        if "-" in token:

            parts = [
                part
                for part in token.split("-")
                if part
            ]

            expanded.extend(parts)

        else:

            expanded.append(token)

    return expanded