"""
realign_recordings (pipeline/build_segment_alignment.py) scopes a re-run to
just the recordings a review correction touched, merging the result into
the existing segment_alignments/debug/recording-alignment outputs instead
of discarding every other recording's prior alignment. _merge is the one
non-obvious piece of that: which old entries survive a scoped re-run.
"""

from pipeline.build_segment_alignment import _merge


def test_merge_keeps_untouched_entries_and_appends_new():
    existing = ["a", "b", "c"]
    new = ["B2"]
    result = _merge(existing, new, is_stale=lambda x: x == "b")
    assert result == ["a", "c", "B2"]


def test_merge_with_nothing_stale_just_appends():
    assert _merge(["a", "b"], ["c"], is_stale=lambda x: False) == ["a", "b", "c"]


def test_merge_on_empty_existing():
    assert _merge([], ["a"], is_stale=lambda x: True) == ["a"]
