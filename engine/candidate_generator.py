from collections import defaultdict

from utils.models import (
    Candidate,
    Evidence,
    Vote,
    SegmentMetadata,
    MasterDatabase,
)

from utils.scoring import ngram_weight, word_idf, STOPWORDS
from utils.debug import ids_to_text
from utils.ngrams import generate
from utils.choose_ngram import choose_ngram_sizes
from utils.search import partial_matches
from engine.fuzzy_matcher import fuzzy_match_word


def add_evidence(votes, database, n, offset, position, gram, weight):
    """Helper to add evidence to a candidate vote."""
    predicted_start = position - offset
    vote = votes[predicted_start]
    vote.score += weight
    vote.evidence.append(
        Evidence(
            offset=offset,
            master_position=position,
            gram_ids=gram,
            gram_text=ids_to_text(gram, database),
            weight=round(weight, 3),
            ngram_size=n
        )
    )

def generate_candidates(
    segment: SegmentMetadata,
    database: MasterDatabase,
    ngram_size: int = 3,
    top_k: int = 10,
) -> list[Candidate]:
    
    votes = defaultdict(Vote)
    ngram_sizes = choose_ngram_sizes(len(segment.word_ids))
    
    # -------------------------
    # 1. Exact 2-gram / 3-gram Match
    # -------------------------
    for n in ngram_sizes:
        if n == 1:
            continue # Handle 1-grams separately for fallback
            
        index = database.search_index.get(n, {})
        for offset, gram in generate(segment.word_ids, n):
            
            # Partial match if UNKNOWN (-1) is present
            if -1 in gram:
                for predicted_start, multiplier, word_id in partial_matches(gram, offset, database):
                    weight = database.word_frequency.get(word_id, 1.0) if hasattr(database, "word_frequency") else word_idf(database, word_id)
                    vote = votes[predicted_start]
                    vote.score += multiplier * weight
                    vote.evidence.append(
                        Evidence(
                            offset=offset,
                            master_position=predicted_start + offset,
                            gram_ids=(word_id,),
                            gram_text=database.id_to_word[word_id],
                            weight=round(multiplier * weight, 3),
                            ngram_size=1,
                        )
                    )
                continue
                
            matches = index.get(gram, [])
            if not matches:
                continue
                
            weight = ngram_weight(database, n, gram)
            for position in matches:
                add_evidence(votes, database, n, offset, position, gram, weight)

    # -------------------------
    # 2. 1-gram Fallback
    # -------------------------
    if not votes:
        index = database.search_index.get(1, {})
        for offset, gram in generate(segment.word_ids, 1):
            word_id = gram[0]
            if word_id == -1:
                continue
                
            word_text = database.id_to_word[word_id]
            if word_text in STOPWORDS:
                continue # Skip uninformative stopwords in fallback
                
            matches = index.get(gram, [])
            weight = word_idf(database, word_id) * 0.5 # 1-grams have lower confidence
            
            for position in matches:
                add_evidence(votes, database, 1, offset, position, gram, weight)

    # -------------------------
    # 3. Fuzzy Match Fallback
    # -------------------------
    if not votes and segment.unknown_words:
        # Generate candidates from fuzzy matches of unknown words
        for offset, word_id in enumerate(segment.word_ids):
            if word_id == -1:
                # Get original word text
                word_text = segment.canonical_words[offset] if offset < len(segment.canonical_words) else ""
                if not word_text or word_text in STOPWORDS:
                    continue
                    
                fuzzy_hits = fuzzy_match_word(word_text, database, threshold=75)
                
                # Take top 3 fuzzy hits
                for match_id, score_val in fuzzy_hits[:3]:
                    gram = (match_id,)
                    matches = database.search_index.get(1, {}).get(gram, [])
                    
                    # Weight scaled by fuzzy score and IDF
                    weight = word_idf(database, match_id) * (score_val / 100.0) * 0.4
                    
                    for position in matches:
                        add_evidence(votes, database, 1, offset, position, gram, weight)

    # -------------------------
    # Sort and Build Candidates
    # -------------------------
    ranked = sorted(
        votes.items(),
        key=lambda x: x[1].score,
        reverse=True
    )

    candidates = []
    for start, vote in ranked[:top_k]:
        candidates.append(
            Candidate(
                start=start,
                score=round(vote.score, 3),
                matches=len(vote.evidence),
                evidence=vote.evidence
            )
        )

    return candidates