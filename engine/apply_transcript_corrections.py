"""
Phase 4: Apply project-specific corrections to a transcript's token list.

Matching is:
- exact (case-insensitive) token-sequence matching -- no fuzzy
  matching, per the pipeline's determinism requirement.
- longest-phrase-first at every position, so a correction on
  ["Chat", "GPT"] takes priority over a correction on ["Chat"] alone
  when both would match at the same starting position.
- greedy, left-to-right, non-overlapping.
"""

CorrectionsDict = dict[tuple[str, ...], list[str]]


def _apply_corrections_core(
    words: list[str],
    corrections: CorrectionsDict,
) -> tuple[list[str], list[int]]:
    """
    Shared implementation used by both public functions below.

    Returns (new_words, source_positions), where source_positions[i]
    is the index into the *input* `words` that new_words[i] is
    attributed to. For a multi-token match, every output token of the
    replacement is attributed to the first source token of the
    matched span -- the same "first-token-wins" convention already
    used for merges in this pipeline's number normalization.
    """
    if not corrections:
        return list(words), list(range(len(words)))

    lookup = {
        tuple(t.lower() for t in original): replacement
        for original, replacement in corrections.items()
    }
    max_len = max((len(key) for key in lookup), default=1)

    result_words: list[str] = []
    result_sources: list[int] = []

    i, n = 0, len(words)
    while i < n:
        matched = False

        for length in range(min(max_len, n - i), 0, -1):
            window = tuple(w.lower() for w in words[i:i + length])
            replacement = lookup.get(window)
            if replacement is not None:
                result_words.extend(replacement)
                result_sources.extend([i] * len(replacement))
                i += length
                matched = True
                break

        if not matched:
            result_words.append(words[i])
            result_sources.append(i)
            i += 1

    return result_words, result_sources


def apply_transcript_corrections(
    words: list[str],
    corrections: CorrectionsDict,
) -> list[str]:
    """
    Replace any matching token sequences in `words` with their
    corrected form. Tokens with no matching correction are returned
    unchanged; ordering of unaffected tokens is preserved.
    """
    new_words, _ = _apply_corrections_core(words, corrections)
    return new_words


def apply_transcript_corrections_with_mapping(
    words: list[str],
    mapping: list[int],
    corrections: CorrectionsDict,
) -> tuple[list[str], list[int]]:
    """
    Same as `apply_transcript_corrections`, but also carries a
    canonical_mapping-style index array (same length as `words`)
    through the substitution, so a corrected token can still be traced
    back to its original raw-transcript word. Used by the segment
    (re)build step, where `mapping` is `result.canonical_mapping` from
    `canonicalize_text`.
    """
    new_words, source_positions = _apply_corrections_core(words, corrections)
    new_mapping = [mapping[pos] for pos in source_positions]
    return new_words, new_mapping