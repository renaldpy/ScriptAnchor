def partial_matches(
    gram,
    offset,
    database,
):

    """
    Returns (predicted_start, weight_multiplier, matched_word_id)
    for partially-known ngrams.

    Example:
        (-1, 332)
            -> search 'year'

        (71, -1, -1)
            -> search 'then'

        (-1, 109, 24)
            -> search 'billion'
               search 'is'
    """

    unigram_index = database.search_index[1]

    results = []

    known = sum(
        1
        for word_id in gram
        if word_id != -1
    )

    ratio = known / len(gram)
    multiplier = 0.10 * ratio

    for gram_offset, word_id in enumerate(gram):

        if word_id == -1:
            continue

        matches = unigram_index.get((word_id,), [])

        for position in matches:

            predicted_start = position - (offset + gram_offset)

            results.append(
                (
                    predicted_start,
                    multiplier,
                    word_id,
                )
            )

    return results