"""
engine/sentence_window.py

Generates candidate master-script windows (as sentence groups) around
a given absolute master word index, for verification against a
transcript segment.
"""

from utils.models import MasterDatabase


def get_sentence_id(
    database: MasterDatabase,
    master_word_index: int,
) -> int:
    """
    Returns the sentence ID containing a master word.
    """

    return database.master_sentence_ids[master_word_index]


def get_sentence_range(
    database: MasterDatabase,
    sentence_id: int,
) -> tuple[int, int]:
    """
    Returns (start, end) indices of a sentence.
    """

    return database.sentence_ranges[sentence_id]


def extract_sentence(
    database: MasterDatabase,
    sentence_id: int,
) -> tuple[list[str], int]:
    """
    Returns

        canonical_words,
        start_index
    """

    start, end = get_sentence_range(
        database,
        sentence_id,
    )

    return (
        database.canonical_words[start:end + 1],
        start,
    )


def extract_sentences(
    database: MasterDatabase,
    sentence_ids: list[int],
) -> tuple[list[str], int]:
    """
    Extracts multiple consecutive sentences.

    Returns

        canonical_words,
        absolute_start_index
    """

    words = []

    start = None

    for sentence_id in sentence_ids:

        sentence_start, sentence_end = get_sentence_range(
            database,
            sentence_id,
        )

        if start is None:
            start = sentence_start

        words.extend(
            database.canonical_words[
                sentence_start:sentence_end + 1
            ]
        )

    return (
        words,
        start,
    )


def generate_sentence_windows(
    database: MasterDatabase,
    master_word_index: int,
) -> list[tuple[list[str], int]]:
    """
    Generates sentence windows around a candidate.

    Returns

        [
            (words, absolute_start),

            ...
        ]

    Each candidate window is only included if it contains at least one
    word. This is a defensive guard, not a fix for the underlying data
    issue: if `sentence_ranges` / `master_sentence_ids` are internally
    consistent, the "current" window (built directly from the sentence
    that master_word_index belongs to) can never be empty -- only a
    *neighboring* sentence (sentence_id - 1 or sentence_id + 1) could
    legitimately have zero canonical words (e.g. a sentence reduced to
    nothing by canonicalization) or, if the two structures are
    inconsistent with each other, "current" could be empty too. Either
    way, silently building an Edlib window out of zero words is never
    correct, so it's filtered here rather than passed through.

    If you hit the warning below in practice, that's the signal to go
    inspect `sentence_ranges[sentence_id]` and
    `master_sentence_ids[master_word_index]` directly for that segment
    -- this function can only defend against the symptom, not fix a
    bad entry in the underlying sentence index.
    """

    sentence_id = get_sentence_id(
        database,
        master_word_index,
    )

    total_sentences = len(
        database.sentence_ranges
    )

    windows = []

    def _add_if_nonempty(candidate, description):
        words, _ = candidate
        if words:
            windows.append(candidate)
        else:
            print(
                f"\n  *** WARNING: sentence window '{description}' "
                f"(around sentence_id={sentence_id}, "
                f"master_word_index={master_word_index}) produced 0 "
                f"words -- skipped. Check sentence_ranges for an "
                f"empty/malformed entry near this sentence_id. ***\n"
            )

    # ----------------------------------
    # Previous + Current
    # ----------------------------------

    if sentence_id > 0:

        _add_if_nonempty(
            extract_sentences(
                database,
                [sentence_id - 1, sentence_id],
            ),
            "previous+current",
        )

    # ----------------------------------
    # Current
    # ----------------------------------

    _add_if_nonempty(
        extract_sentence(
            database,
            sentence_id,
        ),
        "current",
    )

    # ----------------------------------
    # Current + Next
    # ----------------------------------

    if sentence_id < total_sentences - 1:

        _add_if_nonempty(
            extract_sentences(
                database,
                [sentence_id, sentence_id + 1],
            ),
            "current+next",
        )

    return windows