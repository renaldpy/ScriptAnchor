"""
Tests for engine/phase1_timeline.py: the timeline seam. Given each
recording's anchors and coarse alignment, it measures the speaking
rate, places every recording, lays unmatched recordings out on one
extra track, and assigns tracks.
"""

import math

import pytest

from utils.models import Recording, RecordingAlignment
from engine.recording_placement import Anchor
from engine.phase1_timeline import RecordingInput, build_phase1_timeline

WORDS_PER_SECOND = 2.0
RATE_ANCHOR_COUNT = 40


def make_recording(name: str, duration: float) -> Recording:
    return Recording(recording_file=name, segments=[], duration=duration)


def make_alignment(name: str) -> RecordingAlignment:
    return RecordingAlignment(
        recording_file=name,
        first_word=0,
        last_word=RATE_ANCHOR_COUNT,
        matched_segments=10,
        confidence=0.9,
        coverage=0.9,
    )


def anchors_starting_at(
    start: float,
    words_per_second: float = WORDS_PER_SECOND,
    count: int = RATE_ANCHOR_COUNT,
) -> tuple[Anchor, ...]:
    """
    Anchors for a recording whose file begins at timeline second
    `start`: master word i is spoken `i / wps` seconds into the script,
    so within the file it is spoken at `i / wps - start`. Master words
    start late enough that every recording time is non-negative.
    """
    first_word = max(0, math.ceil(start * words_per_second))
    return tuple(
        Anchor(
            master_word=word,
            recording_time=word / words_per_second - start,
            weight=1.0,
        )
        for word in range(first_word, first_word + count)
    )


def make_input(name: str, start: float, duration: float = 20.0) -> RecordingInput:
    return RecordingInput(
        recording=make_recording(name, duration),
        recording_alignment=make_alignment(name),
        anchors=anchors_starting_at(start),
        transcript_file=f"Output/Transcripts/{name}.txt",
    )


def placed_starts(timeline) -> dict[str, float]:
    return {p.recording_file: p.timeline_start for p in timeline.placements}


def tracks_of(timeline) -> dict[int, list[str]]:
    return {
        track.track_index: [clip.recording_file for clip in track.clips]
        for track in timeline.plan.tracks
    }


def test_each_recording_is_placed_at_the_start_its_anchors_imply():
    # Arrange
    inputs = [make_input("a.m4a", start=3.0), make_input("b.m4a", start=10.0)]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    assert timeline.speaking_rate.words_per_second == pytest.approx(WORDS_PER_SECOND, rel=1e-3)
    assert placed_starts(timeline) == pytest.approx({"a.m4a": 3.0, "b.m4a": 10.0}, abs=1e-2)
    assert timeline.unmatched == ()


def test_a_negative_start_moves_the_whole_timeline_so_it_begins_at_zero():
    # Arrange: a starts 4s before the script; b starts 2s into it
    inputs = [make_input("a.m4a", start=-4.0), make_input("b.m4a", start=2.0)]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    assert placed_starts(timeline) == pytest.approx({"a.m4a": 0.0, "b.m4a": 6.0}, abs=1e-2)
    assert timeline.plan.timeline_start == pytest.approx(0.0, abs=1e-2)


def test_placed_clip_spans_the_whole_recording_file():
    # Arrange
    inputs = [make_input("a.m4a", start=3.0, duration=17.5)]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    clip = timeline.plan.tracks[0].clips[0]
    assert clip.source_start == 0.0
    assert clip.source_end == pytest.approx(17.5)
    assert clip.timeline_end - clip.timeline_start == pytest.approx(17.5, abs=1e-2)


def test_recording_with_no_anchors_is_unmatched():
    # Arrange
    unmatched_input = RecordingInput(
        recording=make_recording("lost.m4a", 12.0),
        recording_alignment=make_alignment("lost.m4a"),
        anchors=(),
        transcript_file="",
    )
    inputs = [make_input("a.m4a", start=3.0), unmatched_input]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    assert timeline.unmatched == ("lost.m4a",)
    assert "lost.m4a" not in placed_starts(timeline)


def test_recording_with_no_coarse_alignment_is_unmatched():
    # Arrange
    no_alignment = RecordingInput(
        recording=make_recording("orphan.m4a", 12.0),
        recording_alignment=None,
        anchors=anchors_starting_at(1.0),
        transcript_file="",
    )

    # Act
    timeline = build_phase1_timeline([make_input("a.m4a", start=3.0), no_alignment])

    # Assert
    assert timeline.unmatched == ("orphan.m4a",)


def test_unmatched_recordings_share_one_extra_track_back_to_back_from_zero():
    # Arrange
    unmatched = [
        RecordingInput(make_recording("b.m4a", 7.0), None, (), ""),
        RecordingInput(make_recording("a.m4a", 5.0), None, (), ""),
    ]
    placed = [make_input("p.m4a", start=3.0)]

    # Act
    timeline = build_phase1_timeline(placed + unmatched)

    # Assert: placed on track 0; unmatched on track 1 in file-name order
    extra = timeline.plan.tracks[1]
    assert [clip.recording_file for clip in extra.clips] == ["a.m4a", "b.m4a"]
    assert extra.clips[0].timeline_start == pytest.approx(0.0)
    assert extra.clips[0].timeline_end == pytest.approx(5.0)
    assert extra.clips[1].timeline_start == pytest.approx(5.0)
    assert extra.clips[1].timeline_end == pytest.approx(12.0)


def test_overlapping_recordings_are_on_different_tracks():
    # Arrange: a runs 3-23s and b runs 5-25s
    inputs = [make_input("a.m4a", start=3.0), make_input("b.m4a", start=5.0)]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    assert tracks_of(timeline) == {0: ["a.m4a"], 1: ["b.m4a"]}


def test_touching_recordings_share_a_track():
    # Arrange: a ends at 3 + 20 = 23 and b starts at 23
    inputs = [make_input("a.m4a", start=3.0), make_input("b.m4a", start=23.0)]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    assert tracks_of(timeline) == {0: ["a.m4a", "b.m4a"]}


def test_no_rate_means_every_recording_is_unmatched_with_a_warning():
    # Arrange: each recording has too few anchors to measure a rate
    thin = RecordingInput(
        recording=make_recording("thin.m4a", 9.0),
        recording_alignment=make_alignment("thin.m4a"),
        anchors=anchors_starting_at(0.0, count=3),
        transcript_file="",
    )

    # Act
    timeline = build_phase1_timeline([thin])

    # Assert
    assert timeline.speaking_rate is None
    assert timeline.unmatched == ("thin.m4a",)
    assert any("speaking rate" in warning for warning in timeline.warnings)


def test_recording_with_no_rate_of_its_own_still_places_using_the_global_rate():
    # Arrange: a is usable; b has too few anchors to have its own rate
    inputs = [
        make_input("a.m4a", start=3.0),
        RecordingInput(
            recording=make_recording("b.m4a", 20.0),
            recording_alignment=make_alignment("b.m4a"),
            anchors=anchors_starting_at(8.0, count=12),
            transcript_file="",
        ),
    ]

    # Act
    timeline = build_phase1_timeline(inputs)

    # Assert
    assert "b.m4a" in placed_starts(timeline)
    assert placed_starts(timeline)["b.m4a"] == pytest.approx(8.0, abs=1e-2)
