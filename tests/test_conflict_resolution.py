import pytest

from engine.conflict_resolution import word_time, timeline_position
from engine.recording_placement import Anchor
from utils.models import AudioClipPlan


def _audio_clip(recording_file, source_start, source_end, timeline_start):
    duration = source_end - source_start
    return AudioClipPlan(
        recording_file=recording_file,
        source_start=source_start, source_end=source_end,
        timeline_start=timeline_start, timeline_end=timeline_start + duration,
        source_duration=duration, timeline_duration=duration,
        segment_ids=[], confidence=None, reason="test fixture",
        master_first_word=None, master_last_word=None, transcript_file="",
    )


def test_word_time_picks_highest_weight_anchor_for_a_tied_word():
    anchors = [Anchor(master_word=5, recording_time=1.2, weight=0.5),
               Anchor(master_word=5, recording_time=1.0, weight=0.9),
               Anchor(master_word=6, recording_time=2.0, weight=0.9)]
    assert word_time(anchors, 5) == 1.0


def test_word_time_returns_none_for_an_unanchored_word():
    assert word_time([Anchor(master_word=5, recording_time=1.0, weight=0.9)], 99) is None


def test_timeline_position_offsets_from_the_clips_own_frame():
    clip = _audio_clip("RECORDINGS/A.m4a", source_start=2.0, source_end=10.0, timeline_start=10.0)
    anchors = [Anchor(master_word=5, recording_time=3.0, weight=0.9)]
    assert timeline_position(clip, anchors, 5) == 11.0
