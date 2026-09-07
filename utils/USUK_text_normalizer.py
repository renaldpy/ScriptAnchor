"""
US/UK English spelling normalization.

Why this exists
----------------
ASR transcripts and reference/master texts can legitimately use either
British or American spelling ("colour" vs "color", "organise" vs
"organize") without any difference in meaning. If left as-is, these
variants are treated as *different words* during vocabulary lookup and
alignment, which silently breaks matching between a transcript and its
reference text (or between two transcripts of the same speaker).

This module collapses that variation by rewriting every word that has a
known British/American spelling pair to a single canonical spelling,
so downstream vocabulary lookup and alignment only ever have to deal
with one spelling per word.

Canonical spelling chosen: American English.
    This is an arbitrary but fixed choice — the important property is
    that it's a single, consistent direction. Both "colour" and "color"
    become "color"; both "organise" and "organize" become "organize".
    We piggy-back on `breame`'s `get_american_spelling`, which already
    encodes this direction, rather than inventing our own.

Data source
-----------
We use the `breame` library (https://github.com/cdpierse/breame,
PyPI: `breame`), which ships a maintained table of ~1700 British <->
American spelling pairs derived from a well-known, widely cited
US/UK spelling-differences reference list. Deliberately, `breame`'s
spelling module covers *spelling* variants only (colour/color) and
not *vocabulary* variants (pavement/sidewalk, aubergine/eggplant) —
which is exactly the scope we want here: we are normalizing spelling
for lookup purposes, not translating dialects.

Why not fuzzy matching / a spell-checker
-----------------------------------------
Fuzzy matchers and typo-correcting spell-checkers (e.g. edit-distance
based correction) are explicitly avoided because:

- They are non-deterministic in the sense that matches depend on
  distance thresholds, candidate ranking, and dictionary contents that
  can change between library versions/runs — we need normalization to
  be 100% reproducible for alignment.
- They are designed to fix *mistakes* (typos), not to reconcile two
  *correct* spellings. "colour" is not a misspelling of "color" (or
  vice versa) — treating it as one risks "correcting" proper nouns,
  names, or domain terms (e.g. "Miraz", "WhisperX") into unrelated
  dictionary words purely because they're a few edits away from one.
- A direct lookup against a curated British<->American pair table has
  no false-positive risk: a word is only ever rewritten if it is
  *known* to be the other-region spelling of a *specific* target word.

Because of this, unknown words (proper nouns, tool names, acronyms,
words not covered by the spelling table) are always left untouched.
"""


import re
from functools import lru_cache

from breame.spelling import british_spelling_exists, get_american_spelling

# Matches a token as: leading non-letters, a run of letters, trailing
# non-letters. This lets us normalize the spelling of the letter-only
# "core" of a token while leaving any attached punctuation
# (commas, quotes, trailing periods, etc.) untouched and back in place.
_CORE_RE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")


@lru_cache(maxsize=None)
def _canonical_core(core_lower: str) -> str:
    """
    Return the American-English spelling of a lowercase word core,
    or the word unchanged if it has no known British/American pair.

    Cached because transcripts/master texts of tens of thousands of
    tokens re-use the same common words many times over; this keeps
    the per-token cost of normalization to an amortized dict lookup.
    """
    if british_spelling_exists(core_lower):
        # breame's get_american_spelling() always lowercases its
        # output (even for words it doesn't recognize), so we only
        # ever call it once we already know core_lower is a
        # recognized British spelling -- casing is reapplied by the
        # caller afterwards.
        return get_american_spelling(core_lower)
    return core_lower


def _apply_case(original_core: str, canonical_lower: str) -> str:
    """
    Reapply the casing pattern of `original_core` onto
    `canonical_lower` (which is always lowercase).

    Handles the common cases: fully upper ("COLOUR" -> "COLOR"),
    capitalized ("Colour" -> "Color"), and otherwise lowercase
    ("colour" -> "color").
    """
    if original_core.isupper():
        return canonical_lower.upper()
    if original_core[:1].isupper():
        return canonical_lower[:1].upper() + canonical_lower[1:]
    return canonical_lower


def normalize_us_uk_words(words: list[str]) -> list[str]:
    """
    Normalize British/American spelling variants to a single
    canonical (American) spelling, word-for-word.

    - Preserves list length and token ordering (no merging/splitting).
    - Preserves capitalization and any punctuation already attached
      to a token.
    - Leaves unknown words (proper nouns, acronyms, tokens with no
      recognized British/American spelling pair) exactly unchanged.
    - Deterministic: same input always produces the same output.

    Args:
        words: Tokenized words, e.g. ["colour", "is", "red"].

    Returns:
        A list of the same length, with spelling variants normalized,
        e.g. ["color", "is", "red"].
    """
    normalized = []

    for word in words:
        match = _CORE_RE.match(word)
        if not match:
            # No letter run to normalize (pure punctuation, numbers,
            # empty string, etc.) -- leave untouched.
            normalized.append(word)
            continue

        prefix, core, suffix = match.groups()
        canonical_lower = _canonical_core(core.lower())

        if canonical_lower == core.lower():
            # Either unknown, or already the canonical spelling --
            # keep the original token verbatim (avoids needlessly
            # rebuilding an identical string).
            normalized.append(word)
            continue

        canonical_core = _apply_case(core, canonical_lower)
        normalized.append(f"{prefix}{canonical_core}{suffix}")

    return normalized