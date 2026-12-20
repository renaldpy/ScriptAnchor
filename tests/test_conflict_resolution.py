import pytest

from engine.conflict_groups import ConflictGroup
from engine.conflict_resolution import apply_conflict_decisions, word_time, timeline_position
from engine.recording_placement import Anchor
from utils.conflict_decisions_file import ConflictAssignment, ConflictDecision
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


def test_apply_conflict_decisions_splices_the_resolved_span_and_shifts_later_clips():
    # A and B both speak words 10-15; words 0-9 on A end at timeline 10.0.
    # Anchors: one real second per word, A and B start at the same pace.
    anchors = {
        "A": [Anchor(w, float(w), 1.0) for w in range(10, 16)],
        "B": [Anchor(w, float(w) - 10.0, 1.0) for w in range(10, 16)],  # B is 10s "faster" to start, same pace
    }
    clip_a = _audio_clip("A", source_start=10.0, source_end=16.0, timeline_start=10.0)
    clip_b = _audio_clip("B", source_start=0.0, source_end=6.0, timeline_start=10.0)
    clip_after = _audio_clip("C", source_start=0.0, source_end=4.0, timeline_start=16.0)
    group = ConflictGroup("10:[...]", 10, 15, ("A", "B"))
    decision = ConflictDecision((ConflictAssignment(10, 12, "A"), ConflictAssignment(13, 15, "B")))

    result = apply_conflict_decisions(
        [clip_a, clip_b, clip_after], [group], {"10:[...]": decision}, anchors)

    recordings = {c.recording_file for c in result}
    assert recordings == {"A", "B", "C"}
    assert len([c for c in result if c.recording_file in ("A", "B")]) == 2  # old 2 -> new 2, 1:1 here
    after = next(c for c in result if c.recording_file == "C")
    assert after.timeline_start == pytest.approx(16.0)  # no drift in this symmetric case


def test_apply_conflict_decisions_leaves_unresolved_conflicts_untouched():
    clip_a = _audio_clip("A", 10.0, 16.0, 10.0)
    clip_b = _audio_clip("B", 0.0, 6.0, 10.0)
    group = ConflictGroup("10:[...]", 10, 15, ("A", "B"))
    result = apply_conflict_decisions([clip_a, clip_b], [group], {}, {})
    assert result == (clip_a, clip_b)


def test_apply_conflict_decisions_raises_on_an_unanchored_assignment_boundary():
    clip_a = _audio_clip("A", 10.0, 16.0, 10.0)
    clip_b = _audio_clip("B", 0.0, 6.0, 10.0)
    group = ConflictGroup("10:[...]", 10, 15, ("A", "B"))
    decision = ConflictDecision((ConflictAssignment(10, 15, "A"),))
    with pytest.raises(ValueError):
        apply_conflict_decisions([clip_a, clip_b], [group], {"10:[...]": decision},
                                  {"A": [], "B": []})  # no anchors at all for A
