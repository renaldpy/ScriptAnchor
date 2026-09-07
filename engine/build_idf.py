from math import log
from utils.models import MasterDatabase


def compute_idf(
    database: MasterDatabase,
) -> dict[int, float]:
    """
    Compute an IDF-style importance score for every word.

    Frequent words receive low weights.

    Rare words receive high weights.

    Returns
    -------
    dict[int, float]
        Mapping:
            word_id -> importance score
    """

    total_words = max(database.word_count, 1)

    idf_scores = {}

    for word_id in range(database.vocabulary_size):

        frequency = database.ngram_frequency[1].get(
            (word_id,),
            0,
        )

        # Prevent division by zero
        frequency = max(frequency, 1)

        idf = log(
            total_words / frequency
        )

        idf_scores[word_id] = round(idf, 4)

    return idf_scores