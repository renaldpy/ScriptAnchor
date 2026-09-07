from utils.models import (
    Alignment,
    SegmentMetadata,
    MasterDatabase,
)

from utils.scoring import word_idf

def refine_boundary(
    alignment: Alignment,
    segment: SegmentMetadata,
    database: MasterDatabase,
) -> tuple[int, int]:
    """
    Expand a verified anchor into the full segment boundaries.
    Uses the traceback evidence to find the first and last reliable matches,
    preventing boundary bleed into adjacent noisy regions.
    """

    traceback = alignment.traceback
    
    if not traceback:
        return alignment.master_anchor, alignment.master_anchor

    # Find all MATCH operations
    matches = [step for step in traceback if step.operation == "MATCH"]
    
    if not matches:
        return alignment.master_anchor, alignment.master_anchor
        
    # We want to find the first and last "reliable" match.
    # A match is reliable if its IDF is above a certain threshold (i.e. not a stopword),
    # or if it's directly adjacent to other matches (part of an anchor).
    
    first_master = matches[0].master_index
    last_master = matches[-1].master_index
    
    # --------------------------------------------------
    # Left Boundary Refinement
    # --------------------------------------------------
    # Scan from the start of the traceback until we find a reliable anchor point
    
    for step in matches:
        word = step.segment_word
        if word == -1:
            continue
            
        # word_score = word_idf(word)
        word_score = 1

        if database:
            #TODO: this as well
            word_text = step.segment_word
            # if database.entities and word_text in database.entities:
            #     word_score *= 1.5
            if word_text.replace('.', '').isdigit():
                word_score *= 1.5
                
        # If it's a reasonably informative word (IDF > threshold or boosted)
        # or if it's just the best we have, lock the left boundary.
        if word_score > 1.0: 
            first_master = step.master_index
            break

    # --------------------------------------------------
    # Right Boundary Refinement
    # --------------------------------------------------
    # Scan backwards from the end of the traceback
    
    for step in reversed(matches):
        word = step.segment_word
        if word == -1:
            continue
            
        # word_score = word_idf(word)
        word_score = 1

        if database:
            word_text = step.segment_word
            # if database.entities and word_text in database.entities:
            #     word_score *= 1.5
            if word_text.replace('.', '').isdigit():
                word_score *= 1.5

        if word_score > 1.0:
            last_master = step.master_index
            break
            
    # Ensure bounds are well-formed
    if first_master > last_master:
        first_master = last_master

    return first_master, last_master