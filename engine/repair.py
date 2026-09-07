from dataclasses import replace

from utils.models import SegmentMetadata, MasterDatabase

def attempt_alignment_repair(segment: SegmentMetadata, database: MasterDatabase) -> tuple[bool, SegmentMetadata]:
    """
    Attempts lightweight deterministic repairs on the segment text before alignment.
    For example, merging "black well" into "blackwell", or splitting "machinelearning"
    into "machine learning" if they exist in the master database phrases/entities.

    Returns (True, a new repaired SegmentMetadata) if a repair was made,
    or (False, segment) unchanged otherwise. Never mutates `segment`.
    """

    #TODO: implement repair and it's utility classes for MasterDatabase V2
    # might even scrap this and implement manual repair options
    mutated = False
    new_words = []
    
    i = 0
    words = segment.canonical_words
    
    while i < len(words):
        # 1. Try to merge two words into a known entity or phrase
        if i < len(words) - 1:
            merged = words[i] + words[i+1]
            if database.entities and merged in database.entities:
                new_words.append(merged)
                i += 2
                mutated = True
                continue
                
            merged_no_space = words[i] + words[i+1]
            if database.word_to_id.get(merged_no_space) is not None:
                 new_words.append(merged_no_space)
                 i += 2
                 mutated = True
                 continue
                 
        # 2. Try to split an unknown word that combines two known words
        word = words[i]
        if database.word_to_id.get(word) is None:
            # Simple heuristic: split in half or look for known sub-words
            # For simplicity, we just check if it's in KNOWN_PHRASES missing a space
            from engine.phrase_dictionary import KNOWN_PHRASES
            for phrase in KNOWN_PHRASES:
                if phrase.replace(" ", "") == word:
                    new_words.extend(phrase.split())
                    mutated = True
                    break
            else:
                new_words.append(word)
        else:
            new_words.append(word)
            
        i += 1
        
    if not mutated:
        return False, segment

    # Rebuild IDs
    new_ids = []
    new_unknown = []
    for w in new_words:
        if w in database.word_to_id:
            new_ids.append(database.word_to_id[w])
        else:
            new_ids.append(-1)
            new_unknown.append(w)

    repaired_segment = replace(
        segment,
        canonical_words=new_words,
        word_ids=new_ids,
        unknown_words=new_unknown,
    )

    return True, repaired_segment
