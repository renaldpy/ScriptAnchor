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


def test_apply_conflict_decisions_keeps_clip_portions_outside_the_conflict_span():
    # A covers words 0-9, B covers words 3-7; only words 3-5 conflict.
    anchors = {
        "A": [Anchor(w, float(w), 1.0) for w in range(0, 10)],
        "B": [Anchor(w, float(w - 3), 1.0) for w in range(3, 8)],
    }
    clip_a = _audio_clip("A", 0.0, 10.0, 0.0)
    clip_b = _audio_clip("B", 0.0, 5.0, 3.0)
    group = ConflictGroup("3:[...]", 3, 5, ("A", "B"))
    decision = ConflictDecision((ConflictAssignment(3, 5, "A"),))

    result = apply_conflict_decisions([clip_a, clip_b], [group], {"3:[...]": decision}, anchors)

    a_clips = sorted((c for c in result if c.recording_file == "A"), key=lambda c: c.timeline_start)
    assert [(c.timeline_start, c.timeline_end) for c in a_clips] == [
        (0.0, 3.0), (3.0, 6.0), (6.0, 10.0),
    ]
    b_clips = [c for c in result if c.recording_file == "B"]
    assert [(c.timeline_start, c.timeline_end, c.source_start, c.source_end) for c in b_clips] == [
        (6.0, 8.0, 3.0, 5.0),
    ]


def test_apply_conflict_decisions_handles_two_resolved_conflicts_sharing_a_recording():
    anchors = {
        "A": [Anchor(w, float(w), 1.0) for w in range(0, 100)],
        "B": [Anchor(w, float(w), 1.0) for w in range(0, 100)],
    }
    clip_a = _audio_clip("A", 0.0, 100.0, 0.0)
    clip_b = _audio_clip("B", 0.0, 100.0, 0.0)
    group1 = ConflictGroup("10:[...]", 10, 12, ("A", "B"))
    group2 = ConflictGroup("50:[...]", 50, 52, ("A", "B"))
    decisions = {
        "10:[...]": ConflictDecision((ConflictAssignment(10, 12, "A"),)),
        "50:[...]": ConflictDecision((ConflictAssignment(50, 52, "B"),)),
    }

    result = apply_conflict_decisions(
        [clip_a, clip_b], [group1, group2], decisions, anchors)

    a_at_10 = [c for c in result if c.recording_file == "A" and c.timeline_start == pytest.approx(10.0)]
    b_at_50 = [c for c in result if c.recording_file == "B" and c.timeline_start == pytest.approx(50.0)]
    assert len(a_at_10) == 1  # the first decision's clip survives the second decision
    assert len(b_at_50) == 1
    assert sum(c.timeline_duration for c in result if c.recording_file == "A") == pytest.approx(97.0)
    assert sum(c.timeline_duration for c in result if c.recording_file == "B") == pytest.approx(97.0)


def test_apply_conflict_decisions_leaves_an_unresolved_conflict_untouched_by_an_unrelated_resolution():
    anchors = {
        "A": [Anchor(w, float(w), 1.0) for w in range(0, 100)],
        "B": [Anchor(w, float(w), 1.0) for w in range(0, 100)],
        "C": [Anchor(w, float(w), 1.0) for w in range(0, 100)],
    }
    clip_a = _audio_clip("A", 0.0, 100.0, 0.0)
    clip_b = _audio_clip("B", 0.0, 100.0, 0.0)
    clip_c = _audio_clip("C", 0.0, 100.0, 0.0)
    resolved_group = ConflictGroup("10:[...]", 10, 12, ("A", "B"))
    unresolved_group = ConflictGroup("70:[...]", 70, 75, ("A", "C"))
    decisions = {"10:[...]": ConflictDecision((ConflictAssignment(10, 12, "A"),))}

    result = apply_conflict_decisions(
        [clip_a, clip_b, clip_c], [resolved_group, unresolved_group], decisions, anchors)

    a_around_70 = [
        c for c in result
        if c.recording_file == "A" and c.timeline_start <= 70.0 < c.timeline_end
    ]
    assert len(a_around_70) == 1
    assert a_around_70[0].timeline_end >= 76.0  # words 70-75 still intact on A


def test_apply_conflict_decisions_raises_a_clear_error_when_a_recording_has_no_anchors_entry_at_all():
    anchors = {"B": [Anchor(w, float(w - 10), 1.0) for w in range(10, 16)]}  # A is missing entirely
    clip_a = _audio_clip("A", 10.0, 16.0, 10.0)
    clip_b = _audio_clip("B", 0.0, 6.0, 10.0)
    group = ConflictGroup("10:[...]", 10, 15, ("A", "B"))
    decision = ConflictDecision((ConflictAssignment(10, 15, "A"),))
    with pytest.raises(ValueError, match="no anchors at all for A"):
        apply_conflict_decisions([clip_a, clip_b], [group], {"10:[...]": decision}, anchors)


def test_apply_conflict_decisions_raises_when_missing_anchor_is_not_the_recordings_true_end():
    # Word 16 is missing from A's anchors, but A has anchors well past it
    # (up to 24) -- the missing word is a hole, not the recording's end.
    anchors = {
        "A": [Anchor(w, float(w), 1.0) for w in range(10, 25) if w != 16],
        "B": [Anchor(w, float(w - 10), 1.0) for w in range(10, 25)],
    }
    clip_a = _audio_clip("A", 10.0, 25.0, 10.0)
    clip_b = _audio_clip("B", 0.0, 15.0, 10.0)
    group = ConflictGroup("10:[...]", 10, 15, ("A", "B"))
    decision = ConflictDecision((ConflictAssignment(10, 15, "A"),))  # needs an anchor for word 16
    with pytest.raises(ValueError):
        apply_conflict_decisions([clip_a, clip_b], [group], {"10:[...]": decision}, anchors)


def test_apply_conflict_decisions_skips_a_stale_decision_whose_range_no_longer_matches_the_group():
    anchors = {
        "A": [Anchor(w, float(w), 1.0) for w in range(10, 20)],
        "B": [Anchor(w, float(w - 10), 1.0) for w in range(10, 20)],
    }
    clip_a = _audio_clip("A", 10.0, 20.0, 10.0)
    clip_b = _audio_clip("B", 0.0, 10.0, 10.0)
    group = ConflictGroup("10:[...]", 10, 18, ("A", "B"))  # grew since the decision was saved
    stale_decision = ConflictDecision((ConflictAssignment(10, 15, "A"),))  # only covers 10-15

    result = apply_conflict_decisions([clip_a, clip_b], [group], {"10:[...]": stale_decision}, anchors)

    assert result == (clip_a, clip_b)
