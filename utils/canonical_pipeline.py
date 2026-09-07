import re

from utils.normalize import (
    tokenize, split_into_sentences
)

from utils.models import CanonicalResult

from utils.USUK_text_normalizer import (
    normalize_us_uk_words,
)

from engine.number_normalizer import (
    expand_numbers,
)

from engine.token_expanders import (
    expand_hyphenated,
)

from engine.contractions import (
    CONTRACTIONS,
)

from engine.lemmatizer import (
    lemmatize_tokens,lemmatize_sentences
)

from utils.normalize import normalize_words


# Matches a token consisting ENTIRELY of non-word characters -- e.g. a
# standalone "." or "," that tokenize() split off from the word it was
# originally attached to (see canonicalize_text()'s docstring below).
_PUNCTUATION_ONLY_RE = re.compile(r"^[^\w]+$")


# ==========================================================
# Canonicalization Stages
# ==========================================================

def lowercase(
    tokens: list[str],
) -> list[str]:

    return [
        token.lower()
        for token in tokens
    ]


def strip_punctuation(
    tokens: list[str],
) -> list[str]:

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

    return [
        word
        for token in tokens
        for word in (
            CONTRACTIONS[token]
            if token in CONTRACTIONS
            else [token]
        )
    ]


CANONICALIZATION_PIPELINE = [

    lowercase,

    strip_punctuation,

    expand_contractions,

    expand_hyphenated,

    expand_numbers,

    split_into_sentences,    

    normalize_words,

]


# ==========================================================
# Public API
# ==========================================================

def canonicalize_text(
    text: str,
) -> tuple[CanonicalResult, list[str]]:  # Or tuple[CanonicalResult, list]
    """
    Complete canonicalization pipeline.

        Raw Text
            │
        Tokenize  
            │
        US / UK normalization 
            │
        Canonicalization pipeline ---> split sentences
            │
        Number expansion
            │
        Lemmatization
            │
        Canonical words

    ============================================================
    FIX: canonical_mapping origin numbering vs tokenize()'s own
    punctuation splitting
    ============================================================
    canonical_mapping's indices are a contract with the CALLER: they
    must index into whatever original per-word array (e.g.
    RecordingSegment.words, or a master narration's flattened
    RecordingWord list) the input `text` was ultimately derived from.
    That array has exactly one entry per real spoken word.

    tokenize(text) doesn't guarantee that same count, though --
    empirically it splits a word's trailing punctuation into its own
    standalone token (e.g. "company." -> ["company", "."]), almost
    certainly so split_into_sentences() has something to detect
    sentence boundaries on. Left uncorrected, `canonical_mapping =
    list(range(len(tokens)))` silently starts counting origins against
    THIS inflated token count instead of the true word count -- every
    origin index past a split point ends up one (or more) higher than
    it should be, eventually exceeding the bounds of the real
    per-word array entirely for a long enough text.

    Fix: standalone punctuation-only tokens (tokens with no word
    characters at all) are dropped immediately after tokenize() +
    US/UK normalization, before origin numbering begins. This assumes
    normalize_us_uk_words() doesn't itself change token count (a
    word-substitution step, not a splitter) -- if that assumption
    ever turns out to be wrong, this fix would need to move earlier.
    These tokens carry no semantic content and would never match a
    real master-script word during alignment regardless, so dropping
    them (rather than just renumbering around them) is strictly
    correct, not just convenient.
    """

    # --------------------------------------------------
    # Original Tokens
    # --------------------------------------------------

    raw_words = tokenize(text)

    # --------------------------------------------------
    # US / UK normalization
    # --------------------------------------------------

    tokens = normalize_us_uk_words(
        raw_words
    )

    # --------------------------------------------------
    # FIX: drop standalone punctuation tokens BEFORE origin
    # numbering, so canonical_mapping's indices stay 1:1 with the
    # true source word count instead of tokenize()'s inflated one.
    # --------------------------------------------------

    tokens = [
        token
        for token in tokens
        if not _PUNCTUATION_ONLY_RE.match(token)
    ]


    # --------------------------------------------------
    # Canonicalization Pipeline
    # --------------------------------------------------
    #
    # We maintain `canonical_mapping` explicitly through every stage
    # that can expand 1 raw token into N canonical tokens (contractions,
    # hyphens, numbers).  The invariant is:
    #
    #   canonical_mapping[i] == index into the ORIGINAL `tokens` list
    #                           (i.e. into the caller's per-word array)
    #                           that produced output token i.
    #
    # For a stage that emits a plain list[str] we update the mapping
    # ourselves by following each input token's expansion.  For a stage
    # that already returns a NormalizedTokens / CanonicalResult (i.e.
    # expand_numbers) we compose its own relative mapping with the
    # current one.

    # Start 1-to-1: token i came from raw word i.
    canonical_mapping: list[int] = list(range(len(tokens)))

    for stage in CANONICALIZATION_PIPELINE:

        if stage.__name__ == "split_into_sentences":
            sentences = stage(tokens)
            # split_into_sentences does NOT change the flat token list
            # or add/remove tokens, so canonical_mapping is unaffected.
            continue

        result = stage(tokens)

        if hasattr(result, "canonical_words"):
            # Stage returned a NormalizedTokens / CanonicalResult whose
            # canonical_mapping is *relative to its own input* (tokens).
            # Compose: new_mapping[i] = canonical_mapping[result.canonical_mapping[i]]
            canonical_mapping = [
                canonical_mapping[idx]
                for idx in result.canonical_mapping
            ]
            tokens = result.canonical_words

        else:
            # Stage returned a plain list[str].  It may have expanded
            # tokens (contractions, hyphens) so we rebuild the mapping
            # by re-running the same expansion logic on the mapping
            # entries rather than the token strings.
            #
            # We do this generically: run the stage on a list of
            # *singleton lists* where each "token" is its own index,
            # then flatten -- but that requires the stage to be
            # index-aware.  Instead we use the simpler paired-list
            # approach: zip tokens with their current mapping values,
            # expand identically, and unzip.
            new_tokens: list[str] = []
            new_mapping: list[int] = []
            for tok, raw_idx in zip(tokens, canonical_mapping):
                expanded = stage([tok])   # expand a single-element list
                new_tokens.extend(expanded)
                new_mapping.extend([raw_idx] * len(expanded))
            canonical_mapping = new_mapping
            tokens = new_tokens



    # --------------------------------------------------
    # Normalize Words (removes leading/trailing punctuations)
    # --------------------------------------------------

    # canonical_words = normalize_words(
    #     tokens
    # )

    # --------------------------------------------------
    # Lemmatization
    # --------------------------------------------------

    canonical_words = lemmatize_tokens(
        tokens
    )

    sentences = lemmatize_sentences(
        sentences
    )



    return CanonicalResult(

        original_text=text,

        raw_words=raw_words,

        canonical_words=canonical_words,

        canonical_mapping=canonical_mapping,

        normalized_words=canonical_words,
        number_normalized_words=canonical_words,

    ), sentences