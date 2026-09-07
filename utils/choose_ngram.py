def choose_ngram_sizes(word_count):
    """
    Decide which n-gram sizes should be used for a segment.
    """

    if word_count >= 8:
        return [3]

    elif word_count >= 4:
        return [3, 2]

    elif word_count == 3:
        return [3, 2]

    elif word_count == 2:
        return [2]

    elif word_count == 1:
        return [1]

    return []