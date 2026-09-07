import re

from engine.number_normalizer import expand_numbers
from engine.token_expanders import expand_hyphenated
from engine.contractions import CONTRACTIONS
from utils.USUK_text_normalizer import normalize_us_uk_words


# ==========================================================
# Stage 1
# ==========================================================

def lowercase(
    tokens: list[str],
) -> list[str]:
    """
    Lowercase every token.
    """

    return [
        token.lower()
        for token in tokens
    ]


# ==========================================================
# Stage 2
# ==========================================================

def strip_punctuation(
    tokens: list[str],
) -> list[str]:
    """
    Remove surrounding punctuation while preserving characters
    needed by later canonicalization stages.

    Preserved:
        %
        $
        .
        -
        '

    Examples
    --------
    world.
        -> world

    "cuda,"
        -> cuda

    (gpu)
        -> gpu

    26.2%
        -> 26.2%

    second-place
        -> second-place
    """

    cleaned = []

    for token in tokens:

        token = re.sub(
            r"^[^\w$%'.-]+",
            "",
            token,
        )

        token = re.sub(
            r"[^\w$%'.-]+$",
            "",
            token,
        )

        cleaned.append(token)

    return cleaned



def expand_contractions(
    tokens: list[str],
) -> list[str]:
    """
    expands english contractions,   
    
        e.g     
    
            "i'm": ["i", "am"],
            "you're": ["you", "are"],

            "aren't": ["are", "not"],
            "wasn't": ["was", "not"],

            "why's": ["why", "is"],
            "who'll": ["who", "will"],

    """

    return [
        word for token in tokens 
        for word in (CONTRACTIONS[token] if token in CONTRACTIONS else [token])
    ]


# ==========================================================
# Canonicalization Pipeline
# ==========================================================

CANONICALIZATION_PIPELINE = [
    lowercase,
    strip_punctuation,
    expand_contractions,
    expand_hyphenated,
    expand_numbers,
]


# ==========================================================
# Public API
# ==========================================================

def canonicalize_token(
    token: str,
) -> list[str]:
    """
    Convert one raw token into one or more canonical tokens.

    Examples
    --------
    GPU
        -> ["gpu"]

    second-place
        -> ["second", "place"]

    26.2%
        -> ["26.2", "percent"]

    world.
        -> ["world"]

    Complete canonical pipeline.

    Used by BOTH:
        - master database
        - whisper segments

    Pipeline:

        raw text
            |
        tokenize
            |
    normalize_USUK_words
            |
       normalize_word
            |
      expand_numbers
            |
         lemmatize
            |
       canonical words
    """

    tokens = [token]

    for stage in CANONICALIZATION_PIPELINE:
        tokens = stage(tokens)

    return tokens
