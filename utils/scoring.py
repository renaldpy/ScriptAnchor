import math

STOPWORDS = {
    "the", "a", "an", "has", "is", "was", "to", "of", "and", "in",
    "that", "it", "for", "on", "with", "as", "at", "by", "this",
    "are", "be", "or", "from", "but", "not", "what", "all", "were",
    "we", "when", "your", "can", "said", "there", "use", "an",
    "each", "which", "she", "do", "how", "their", "if", "will",
    "up", "other", "about", "out", "many", "then", "them", "these",
    "so", "some", "her", "would", "make", "like", "him", "into"
}

def ngram_weight(database, n, gram):

    frequency = (
        database.ngram_frequency[n]
        .get(gram, 1)
    )

    # inverse frequency
    return math.log(
        database.word_count / frequency
    )

def word_idf(database, word_id: int) -> float:
    """
    Returns the IDF weight for a word, looked up from the database's
    precomputed per-word IDF table (database.word_idf).
    """
    if word_id < 0:
        return 0.5  # Unknown words get a base low weight
    return database.word_idf.get(word_id, 1.0)