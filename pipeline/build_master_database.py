import pickle
import json
import math

from collections import Counter, defaultdict

from utils.canonical_pipeline import (
    canonicalize_text,
)

from utils.ngrams import generate

from utils.models import MasterDatabase

from utils.normalize import tokenize



MASTER_SCRIPT = "Narration/master_script.txt"

OUTPUT_DATABASE = "Data/master_database.pkl"

OUTPUT_JSON = "Meta/master_database.json"

MAX_NGRAM = 3



def main():

    with open(
        MASTER_SCRIPT,
        encoding="utf8"
    ) as f:
        text = f.read()





    result, sentences = canonicalize_text(text)



    master_words = result.raw_words
    canonical_words = result.canonical_words
    canonical_mapping = result.canonical_mapping

    # -----------------------------------
    # Sentence ID List Generation
    # -----------------------------------

    master_canonical_words_list = []
    master_sentence_ids = []
    sentence_ranges = []
    sentence_id = 0

    # Use the original text to get sentences without re-processing
    # Assuming sentences is a list of word lists
    for sentence in sentences:
        start = len(master_canonical_words_list)
        
        
        master_canonical_words_list.extend(sentence)

        end = len(master_canonical_words_list) -1
        
        sentence_ranges.append(
            (start,
            end)
        )

        master_sentence_ids.extend(
            [sentence_id] * len(sentence)
        )

        sentence_id += 1




    """
     ============================================================================
     DIFFERENCES BETWEEN CANONICAL_WORDS, SENTENCE, AND MASTER_CANONICAL_WORDS
     ============================================================================
    
     CANONICAL_WORDS:
       - Format: Flat list of strings (List[str])
       - Punctuation: NO periods at sentence boundaries
       - Purpose: Raw/stemmed version used for mapping and further processing
       - Example: 'world', 'nvidia', 'collapse', 'begin', 'explode'
    
     SENTENCE:
       - Format: Nested list of strings (List[List[str]])
       - Punctuation: HAS periods at sentence boundaries ('.')
       - Purpose: Final canonicalized text with sentence boundaries preserved
       - Example: ['world.'], ['nvidia.'], ['collapsing.']
    
     MASTER_CANONICAL_WORDS_LIST:
       - Format: Flat list of strings (List[str])
       - Punctuation: HAS periods at sentence boundaries ('.')
       - Purpose: Flattened version of SENTENCE for sequential processing
       - Example: 'world.', 'nvidia.', 'collapsing.'
    
     KEY RELATIONSHIPS:
       1. CANONICAL_WORDS + sentence boundary punctuation → MASTER_CANONICAL_WORDS
       2. MASTER_CANONICAL_WORDS_LIST → split into sentences → SENTENCE
       3. SENTENCE → flattened → MASTER_CANONICAL_WORDS
    
     IMPORTANT NOTE:
       SENTENCE and MASTER_CANONICAL_WORDS_LIST contain IDENTICAL content.
       They only differ in data structure (nested vs flat).
       
       CANONICAL_WORDS is the raw version WITHOUT sentence boundary punctuation.
    
     CRITICAL FOR THE CODE:
       The 'sentences' returned from canonicalize_text() is ALREADY in its
       final canonicalized form. You should NOT call canonicalize_text() again
       on each sentence, as this will revert the corrections back to the
       raw/stemmed version (CANONICAL_WORDS).
    
       ✅ CORRECT: Use sentences directly
          for sentence in sentences:
              master_canonical_words_list.extend(sentence)
    
       ❌ WRONG: Don't re-canonicalize
          for sentence in sentences:
              result, _ = canonicalize_text(" ".join(sentence))   This loses corrections!
              master_canonical_words_list.extend(result.canonical_words)   Gets raw version!
    
     ============================================================================
     """


    


    # -----------------------------------
    # Vocabulary
    # -----------------------------------

    frequency = Counter(
        canonical_words
    )


    sorted_words = [
        word
        for word, _
        in frequency.most_common()
    ]


    word_to_id = {
        word:i
        for i,word
        in enumerate(sorted_words)
    }


    id_to_word = sorted_words



    master_word_ids = [
        word_to_id[word]
        for word in canonical_words
    ]

    # -----------------------------------
    # Per-word IDF
    # -----------------------------------
    # Same log(N / frequency) formula as ngram_weight() in
    # utils/scoring.py, applied per-word instead of per-ngram.

    word_idf = {
        word_to_id[word]: math.log(len(master_word_ids) / freq)
        for word, freq in frequency.items()
    }

    # -----------------------------------
    # NGRAM INDEX
    # -----------------------------------

    search_index = {}

    ngram_frequency = {}


    for n in range(
        1,
        MAX_NGRAM+1
    ):

        table = defaultdict(list)


        for pos,gram in generate(
            master_word_ids,
            n
        ):
            table[gram].append(pos)



        search_index[n] = dict(table)


        ngram_frequency[n] = {
            gram:len(pos)
            for gram,pos
            in table.items()
        }



    database = MasterDatabase(

        version=3,

        word_count=len(master_word_ids),

        vocabulary_size=len(word_to_id),

        word_to_id=word_to_id,

        id_to_word=id_to_word,

        master_word_ids=master_word_ids,

        search_index=search_index,

        ngram_frequency=ngram_frequency,


        # -----------------------------
        # Canonical representation
        # -----------------------------

        canonical_words=
            canonical_words,

        master_canonical_mapping=
            canonical_mapping,


        # -----------------------------
        # Metadata placeholders
        # -----------------------------

        word_idf=word_idf,

        stopword_ids=set(),

        entity_ids=set(),

        phrase_index={},



        # -----------------------------
        # Master Sentencce Breakdown
        # -----------------------------

        master_sentence_ids=master_sentence_ids,

        sentence_ranges=sentence_ranges,

        master_canonical_words=master_canonical_words_list,


        

    )




    with open(
        OUTPUT_DATABASE,
        "wb"
    ) as f:

        pickle.dump(
            database,
            f
        )



    debug = {

        "raw_words":
            master_words,

        "canonical_words":
            canonical_words,

        "word_to_id":
            word_to_id,

        "master_word_ids":
            master_word_ids,
    }



    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf8"
    ) as f:

        json.dump(
            debug,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print(f"LEN OF CONONICAL:          {len(canonical_words)}")
    print(f"LEN OF MASTER CONONICAL:   {len(master_canonical_words_list)}")





if __name__ == "__main__":
    main()