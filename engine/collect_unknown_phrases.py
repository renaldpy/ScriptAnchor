"""
Phase 2: Collect unknown transcript phrases from segment metadata.

A token is "unknown" if it failed vocabulary lookup during
build_segment_metadata (its `word_ids` entry is -1, see
engine/segment_builder.py). This groups *adjacent* unknown tokens into
phrases -- ASR mistakes like "Chad GPT" for "ChatGPT" usually span
more than one token -- counts how often each phrase occurs, and
returns them ordered by frequency so a reviewer can triage the
highest-impact issues first.

Non-adjacent unknown tokens are intentionally NOT merged: "Chad ...
GPT" with a known word in between is almost always two unrelated
issues, not one phrase error.
"""

from utils.models import UnknownOccurrence, UnknownPhrase

# How many known words of context to show on each side of an unknown
# phrase, for a human reviewer.
CONTEXT_WINDOW = 5


def _adjacent_runs(positions: list[int]) -> list[tuple[int, int]]:
    """Group a sorted list of token indices into (start, end) inclusive runs of consecutive integers."""
    if not positions:
        return []

    runs = []
    run_start = positions[0]
    prev = positions[0]

    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        runs.append((run_start, prev))
        run_start = pos
        prev = pos

    runs.append((run_start, prev))
    return runs


def _context(words: list[str], start: int, end: int, window: int = CONTEXT_WINDOW) -> str:
    """Build a plain-text snippet of `words` around [start, end], for display purposes only."""
    lo = max(0, start - window)
    hi = min(len(words), end + 1 + window)
    return " ".join(words[lo:hi])


def collect_unknown_phrases(segment_metadata) -> dict[str, UnknownPhrase]:
    """
    Extract unknown phrases from a list of SegmentMetadata.

    Unknown token positions are recovered from `segment.word_ids`
    (-1 == unknown), matched positionally against
    `segment.canonical_words`. This reuses information that already
    exists on SegmentMetadata rather than requiring a new stored field.

    Returns a dict keyed by the lowercase, space-joined phrase, sorted
    by frequency descending (a plain dict preserves insertion order in
    Python 3.7+, so iteration order == sort order).
    """

    phrases: dict[str, UnknownPhrase] = {}

    for segment in segment_metadata:
        unknown_positions = [
            i for i, word_id in enumerate(segment.word_ids) if word_id == -1
        ]

        for start, end in _adjacent_runs(unknown_positions):
            tokens = segment.canonical_words[start:end + 1]
            key = " ".join(t.lower() for t in tokens)

            phrase_entry = phrases.get(key)
            if phrase_entry is None:
                phrase_entry = UnknownPhrase(phrase=key, frequency=0, occurrences=[])
                phrases[key] = phrase_entry

            phrase_entry.occurrences.append(
                UnknownOccurrence(
                    segment_id=segment.id,
                    unknown_tokens=tokens,
                    transcript_context=_context(segment.canonical_words, start, end),
                    # Master-side context isn't derivable at this
                    # stage: an unknown phrase has no vocabulary match
                    # by definition, and alignment (which would locate
                    # a master-script window) hasn't run yet. Left
                    # blank; a reviewer tool can backfill it later if
                    # alignment data becomes available.
                    master_context="",
                    token_start=start,
                    token_end=end,
                )
            )
            phrase_entry.frequency += 1

    return dict(
        sorted(phrases.items(), key=lambda item: item[1].frequency, reverse=True)
    )