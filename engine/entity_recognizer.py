import re
from utils.scoring import STOPWORDS

# Pre-defined known entities
KNOWN_ENTITIES = {
    "nvidia", "blackwell", "portugal", "cuda", "jensen", "openai", "netflix",
    "gpt", "hopper", "tensor", "gpu", "cpu", "h100", "a100", "microsoft", "google", "meta"
}

def extract_entities_from_text(raw_text: str) -> set[str]:
    """
    Rule-based extraction of entities from raw, un-normalized text.
    Looks for capitalized words that aren't at the start of a sentence.
    Returns a set of lowercase entity strings.
    """
    entities = set(KNOWN_ENTITIES)
    
    # Split by sentence boundaries to avoid tagging sentence starters
    sentences = re.split(r'[.!?]+', raw_text)
    
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
            
        # Skip the first word, check the rest for capitalization
        for word in words[1:]:
            # Remove punctuation
            clean_word = re.sub(r"[^\w\s']", "", word)
            if not clean_word:
                continue
                
            if clean_word[0].isupper() and clean_word.lower() not in STOPWORDS:
                entities.add(clean_word.lower())
                
    return entities
