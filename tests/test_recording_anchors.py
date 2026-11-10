"""
Tests for engine/recording_placement.collect_anchors: one anchor per
matched word, taken from the alignment traceback, and only when the
word's timing and text are trustworthy.
"""

from types import SimpleNamespace

from engine.recording_placement import collect_anchors
from utils.models import Recording, RecordingSegment, RecordingWord


def _recording(words: list[RecordingWord]) -> Recording:
    segment = RecordingSegment(
        id=1,
        recording_file="take.m4a",
        start=0.0,
        end=10.0,
        text="",
        words=words,
        speaker=None,
    )
    return Recording(recording_file="take.m4a", segments=[segment], duration=10.0)


def _timed(word: str, start: float) -> RecordingWord:
    return RecordingWord(word=word, start=start, end=start + 0.3, score=None, speaker=None)


def _step(segment_index, master_index, segment_word, operation="MATCH"):
    return SimpleNamespace(
        segment_index=segment_index,
        master_index=master_index,
        segment_word=segment_word,
        master_word=master_index,
        operation=operation,
    )


# collect_anchors reads only these fields from the alignment objects.
def _segment_alignment(verified=True, confidence=0.8):
    return SimpleNamespace(
        verified=verified, master_start=0, master_end=10, confidence=confidence,
    )


def _alignment(steps):
    return SimpleNamespace(traceback=steps)


def _metadata(mapping):
    return SimpleNamespace(canonical_mapping=mapping)


def test_each_matched_word_becomes_one_anchor_with_its_spoken_time():
    # Arrange
    recording = _recording([_timed("hello", 1.0), _timed("world", 1.5)])
    steps = [_step(0, 40, "hello"), _step(1, 41, "world")]

    # Act
    anchors, skipped = collect_anchors(
        recording,
        {1: _segment_alignment(confidence=0.8)},
        {1: _alignment(steps)},
        {1: _metadata([0, 1])},
    )

    # Assert
    assert [(a.master_word, a.recording_time) for a in anchors] == [(40, 1.0), (41, 1.5)]
    assert all(a.weight == 0.8 for a in anchors)
    assert skipped == 0


def test_insertions_and_deletions_are_not_anchors():
    # Arrange
    recording = _recording([_timed("hello", 1.0)])
    steps = [
        _step(0, 40, "hello", operation="INSERT"),
        _step(0, None, None, operation="DELETE"),
    ]

    # Act
    anchors, _ = collect_anchors(
        recording,
        {1: _segment_alignment()},
        {1: _alignment(steps)},
        {1: _metadata([0])},
    )

    # Assert
    assert anchors == []


def test_untimed_word_is_skipped_and_counted():
    # Arrange: WhisperX left this word without timing
    untimed = RecordingWord(word="hello", start=None, end=None, score=None, speaker=None)
    recording = _recording([untimed])

    # Act
    anchors, skipped = collect_anchors(
        recording,
        {1: _segment_alignment()},
        {1: _alignment([_step(0, 40, "hello")])},
        {1: _metadata([0])},
    )

    # Assert
    assert anchors == []
    assert skipped == 1


def test_word_that_does_not_match_the_recording_is_skipped_and_counted():
    # Arrange: the traceback says "hello" but the audio word is "banana"
    recording = _recording([_timed("banana", 1.0)])

    # Act
    anchors, skipped = collect_anchors(
        recording,
        {1: _segment_alignment()},
        {1: _alignment([_step(0, 40, "hello")])},
        {1: _metadata([0])},
    )

    # Assert
    assert anchors == []
    assert skipped == 1


def test_unverified_segment_alignment_contributes_no_anchors():
    # Arrange
    recording = _recording([_timed("hello", 1.0)])

    # Act
    anchors, _ = collect_anchors(
        recording,
        {1: _segment_alignment(verified=False)},
        {1: _alignment([_step(0, 40, "hello")])},
        {1: _metadata([0])},
    )

    # Assert
    assert anchors == []


def test_segment_without_metadata_contributes_no_anchors():
    # Arrange
    recording = _recording([_timed("hello", 1.0)])

    # Act
    anchors, _ = collect_anchors(
        recording,
        {1: _segment_alignment()},
        {1: _alignment([_step(0, 40, "hello")])},
        {},
    )

    # Assert
    assert anchors == []
