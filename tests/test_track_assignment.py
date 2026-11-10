"""
Tests for engine/track_assignment.py: placed recordings go on the
lowest-numbered track where they don't overlap, and unmatched
recordings share one extra track after the placed ones.
"""

import random

from utils.models import AudioClipPlan
from engine.track_assignment import assign_tracks


def make_clip(
    recording_file: str,
    timeline_start: float,
    duration: float,
    reason: str = "placed",
) -> AudioClipPlan:
    return AudioClipPlan(
        recording_file=recording_file,
        source_start=0.0,
        source_end=duration,
        timeline_start=timeline_start,
        timeline_end=timeline_start + duration,
        source_duration=duration,
        timeline_duration=duration,
        segment_ids=[],
        confidence=None,
        reason=reason,
        master_first_word=None,
        master_last_word=None,
        transcript_file="",
    )


def files_by_track(plan) -> dict[int, list[str]]:
    return {
        track.track_index: [clip.recording_file for clip in track.clips]
        for track in plan.tracks
    }


def test_overlapping_recordings_go_on_different_tracks():
    # Arrange
    clips = [make_clip("a.m4a", 0, 10), make_clip("b.m4a", 5, 10)]

    # Act
    plan = assign_tracks(clips)

    # Assert
    assert files_by_track(plan) == {0: ["a.m4a"], 1: ["b.m4a"]}


def test_lowest_free_track_is_reused_before_opening_a_new_one():
    # Arrange: c starts after a ends, so it fits track 0, not track 2
    clips = [
        make_clip("a.m4a", 0, 10),
        make_clip("b.m4a", 5, 10),
        make_clip("c.m4a", 12, 8),
    ]

    # Act
    plan = assign_tracks(clips)

    # Assert
    assert files_by_track(plan) == {0: ["a.m4a", "c.m4a"], 1: ["b.m4a"]}


def test_touching_clips_share_a_track():
    # Arrange: b starts at the exact instant a ends
    clips = [make_clip("a.m4a", 0, 10), make_clip("b.m4a", 10, 10)]

    # Act
    plan = assign_tracks(clips)

    # Assert
    assert files_by_track(plan) == {0: ["a.m4a", "b.m4a"]}


def test_reason_does_not_change_track_choice():
    # Arrange: same start, one labelled "alternate" -- file name alone
    # decides who gets track 0
    clips = [
        make_clip("b.m4a", 0, 10, reason="alternate"),
        make_clip("a.m4a", 0, 10, reason="placed"),
    ]

    # Act
    plan = assign_tracks(clips)

    # Assert
    assert files_by_track(plan) == {0: ["a.m4a"], 1: ["b.m4a"]}


def test_result_is_the_same_for_any_input_order():
    # Arrange
    clips = [
        make_clip("a.m4a", 0, 10),
        make_clip("b.m4a", 5, 10),
        make_clip("c.m4a", 12, 8),
        make_clip("d.m4a", 5, 3),
    ]
    shuffled = list(clips)
    random.Random(7).shuffle(shuffled)

    # Act / Assert
    assert files_by_track(assign_tracks(clips)) == files_by_track(
        assign_tracks(shuffled)
    )


def test_unmatched_clips_share_one_extra_track_back_to_back():
    # Arrange: one placed track; two unmatched recordings already laid
    # out back to back from 0 by the planner
    placed = [make_clip("a.m4a", 0, 10)]
    unmatched = [
        make_clip("x.m4a", 0, 5, reason="unmatched"),
        make_clip("y.m4a", 5, 7, reason="unmatched"),
    ]

    # Act
    plan = assign_tracks(placed, unmatched=unmatched)

    # Assert
    assert files_by_track(plan) == {
        0: ["a.m4a"],
        1: ["x.m4a", "y.m4a"],
    }


def test_unmatched_track_follows_last_placed_track_when_placed_overlap():
    # Arrange: two overlapping placed recordings use tracks 0 and 1
    placed = [make_clip("a.m4a", 0, 10), make_clip("b.m4a", 5, 10)]
    unmatched = [make_clip("x.m4a", 0, 5, reason="unmatched")]

    # Act
    plan = assign_tracks(placed, unmatched=unmatched)

    # Assert
    assert files_by_track(plan)[2] == ["x.m4a"]


def test_unmatched_only_goes_on_track_zero():
    # Arrange
    unmatched = [make_clip("x.m4a", 0, 5, reason="unmatched")]

    # Act
    plan = assign_tracks([], unmatched=unmatched)

    # Assert
    assert files_by_track(plan) == {0: ["x.m4a"]}


def test_no_track_holds_overlapping_clips():
    # Arrange
    clips = [make_clip(f"r{i}.m4a", i * 3.0, 9.0) for i in range(12)]

    # Act
    plan = assign_tracks(clips)

    # Assert
    for track in plan.tracks:
        for previous, current in zip(track.clips, track.clips[1:]):
            assert previous.timeline_end <= current.timeline_start
