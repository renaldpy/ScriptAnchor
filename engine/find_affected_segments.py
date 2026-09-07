"""
Phase 6: Find which segments contain a given (pre-correction) phrase.

Used so that adding or updating one correction only triggers a rebuild
of the segments it actually affects, instead of the whole dataset.
"""


def find_affected_segments(original_tokens: list[str], segment_metadata) -> list[int]:
    """
    Return the ids of every segment whose `canonical_words` contains
    `original_tokens` as a contiguous, case-insensitive subsequence.

    A segment's id is included at most once, even if the phrase occurs
    multiple times within that segment.
    """
    target = tuple(t.lower() for t in original_tokens)
    target_len = len(target)

    affected: list[int] = []

    for segment in segment_metadata:
        words_lower = [w.lower() for w in segment.canonical_words]

        for i in range(len(words_lower) - target_len + 1):
            if tuple(words_lower[i:i + target_len]) == target:
                affected.append(segment.id)
                break

    return affected