"""
Review-correction pause (between Stage 2 and Stage 3): _master_window_words
is the one genuinely new piece of index math (web/app.py), reading the
master-script words around a segment's aligned span. Everything else in
that flow (collect_unknown_phrases, find_affected_segments,
rebuild_corrected_segments) is existing, already-used-in-production code;
suggest_correction has its own self-check (engine/suggest_phrase_correction.py).

It also applies the same "usable alignment" bar as
engine/recording_alignment_builder.is_usable_segment_alignment (verified,
coherent master_start/master_end) before trusting an alignment's window --
review_corrections.py predates that check and showed master-script text
for unverified/incoherent alignments too; both now gate on it.

database.id_to_word is a DEDUPED VOCABULARY, not the master script in
order -- master_start/master_end are positions into master_word_ids (one
vocab id per script word), not into id_to_word directly. _database() below
builds a fixture with a repeated word so a regression that indexes
id_to_word by script position (instead of going through master_word_ids)
produces wrong text instead of passing by coincidence.
"""

from types import SimpleNamespace

from web.app import _master_window_words


def _database(script_words, word_count=None):
    """Build a MasterDatabase-shaped fixture from the real master-script
    word sequence, deduping into a vocabulary the way build_master_database.py
    actually does."""
    vocab: list[str] = []
    ids_by_word: dict[str, int] = {}
    master_word_ids = []
    for word in script_words:
        if word not in ids_by_word:
            ids_by_word[word] = len(vocab)
            vocab.append(word)
        master_word_ids.append(ids_by_word[word])
    return SimpleNamespace(
        word_count=word_count if word_count is not None else len(script_words),
        id_to_word=vocab,
        master_word_ids=master_word_ids,
    )


def _alignment(master_start, master_end, verified=True):
    return SimpleNamespace(master_start=master_start, master_end=master_end, verified=verified)


def test_window_follows_script_order_through_deduped_vocab():
    # "b" repeats, so id_to_word == ["a", "b", "c", "d"] (4 entries) while
    # the script itself has 5 words -- id_to_word[i] for script position i
    # would go out of range (or point at the wrong word) past position 3.
    database = _database(["a", "b", "c", "b", "d"])
    alignment = _alignment(1, 2)
    assert _master_window_words(database, alignment, window=10) == ["a", "b", "c", "b", "d"]


def test_window_respects_requested_size():
    database = _database(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"])
    alignment = _alignment(4, 5)
    assert _master_window_words(database, alignment, window=1) == ["d", "e", "f", "g"]


def test_no_alignment_returns_empty():
    assert _master_window_words(_database(["a"]), None) == []


def test_unverified_alignment_returns_empty():
    database = _database(["a", "b", "c", "d", "e"])
    alignment = _alignment(1, 2, verified=False)
    assert _master_window_words(database, alignment, window=10) == []


def test_incoherent_alignment_returns_empty():
    database = _database(["a", "b", "c", "d", "e"])
    alignment = _alignment(3, 1)  # master_end < master_start
    assert _master_window_words(database, alignment, window=10) == []
