# Pre-defined known multi-word phrases that should be kept intact
KNOWN_PHRASES = {
    "standing ovation",
    "machine learning",
    "data center",
    "failure rate",
    "one percent",
    "second place",
    "artificial intelligence",
    "deep learning",
    "large language model"
}

def extract_phrases_from_text(normalized_tokens: list[str]) -> set[tuple[str, ...]]:
    """
    Extracts known phrases from a list of normalized tokens.
    Returns a set of tuple strings representing the phrases.
    """
    phrases = set()
    
    # Pre-parse known phrases into tuple of words
    phrase_tuples = [tuple(p.split()) for p in KNOWN_PHRASES]
    
    for pt in phrase_tuples:
        pt_len = len(pt)
        for i in range(len(normalized_tokens) - pt_len + 1):
            window = tuple(normalized_tokens[i:i+pt_len])
            if window == pt:
                phrases.add(pt)
                
    return phrases
