from rapidfuzz import fuzz

def fuzzy_match_word(word: str, database, threshold=80):
    """
    Search the entire vocabulary for fuzzy matches to a missing word.
    Returns a list of (word_id, match_score) sorted by score.
    """
    matches = []
    
    for i, vocab_word in enumerate(database.id_to_word):
        # Skip very short words for fuzzy matching unless they are identical
        if len(word) < 3 or len(vocab_word) < 3:
            if word == vocab_word:
                matches.append((i, 100.0))
            continue
            
        score = fuzz.ratio(word, vocab_word)
        if score >= threshold:
            matches.append((i, score))
            
    # Sort by best score
    matches.sort(key=lambda x: x[1], reverse=True)
    return matches
