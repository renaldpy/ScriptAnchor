"""Placement, roots and take alignment (D28 part 1)."""
from __future__ import annotations

import pytest

from engine.chain_timeline import (
    ChainInput,
    ChainResult,
    ChainSettings,
    build_chain_timeline,
)
from engine.recording_evidence import RecordingEvidence
from engine.recording_placement import Anchor

SETTINGS = ChainSettings()


def evidence(name, first, last, anchored, status="placed"):
    return RecordingEvidence(
        recording_file=name,
        status=status,
        first_word=first,
        last_word=last,
        anchored_words=tuple(anchored),
        ignored_segments=(),
        candidates=(),
        reason="",
    )


def rec(name, times, first=None, order=0.0, duration=10.0, status="placed",
        anchored=None, extra=()):
    words = sorted(times)
    anchors = tuple(Anchor(w, times[w], 1.0) for w in words) + tuple(extra)
    ev = evidence(
        name,
        words[0] if first is None and words else first,
        words[-1] if words else None,
        words if anchored is None else anchored,
        status,
    )
    return ChainInput(ev, anchors, duration, 0.0, duration, order, name + ".txt")


def starts(result):
    return {c.recording_file: c.timeline_start for c in result.clips}


def test_first_recording_starts_at_zero():
    result = build_chain_timeline([rec("a.wav", {10: 1.0, 11: 1.5})], SETTINGS)
    assert starts(result) == {"a.wav": 0.0}
    clip = result.clips[0]
    assert (clip.source_start, clip.source_end) == (0.0, 10.0)
    assert clip.reason == "placed"
    assert result.breaks == ()


def test_take_aligned_on_first_shared_word():
    a = rec("a.wav", {10: 1.0, 11: 1.5}, order=0)
    b = rec("b.wav", {10: 0.4, 11: 0.9}, order=1)
    s = starts(build_chain_timeline([b, a], SETTINGS))
    assert s["a.wav"] == 0.0
    assert s["b.wav"] == pytest.approx(0.6, abs=1e-3)


def test_alignment_reference_is_earliest_placed_recording():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, order=0)
    b = rec("b.wav", {10: 0.5, 20: 1.0}, order=1)  # starts at 0.5
    c = rec("c.wav", {20: 0.4}, order=2)
    s = starts(build_chain_timeline([c, b, a], SETTINGS))
    assert s["b.wav"] == pytest.approx(0.5, abs=1e-3)
    # via a: 2.0 - 0.4 = 1.6 (via b it would be 1.1)
    assert s["c.wav"] == pytest.approx(1.6, abs=1e-3)


def test_negative_start_shifts_timeline_to_origin():
    a = rec("a.wav", {10: 1.0}, order=0)
    b = rec("b.wav", {10: 2.0}, order=1)
    s = starts(build_chain_timeline([a, b], SETTINGS))
    assert min(s.values()) == 0.0
    assert s["b.wav"] == 0.0
    assert s["a.wav"] == pytest.approx(1.0, abs=1e-3)


def test_recording_without_anchors_is_unknown_not_error():
    a = rec("a.wav", {10: 1.0})
    empty = ChainInput(evidence("e.wav", 5, 6, ()), (), 10.0, 0.0, 10.0, 0, "")
    result = build_chain_timeline([a, empty], SETTINGS)
    assert [c.recording_file for c in result.clips] == ["a.wav"]
    assert [c.recording_file for c in result.unknown_clips] == ["e.wav"]
    assert result.unknown_clips[0].reason == "unknown"
    assert len(result.warnings) == 1 and "e.wav" in result.warnings[0]


def test_stray_segment_anchors_are_ignored_for_alignment():
    a = rec("a.wav", {10: 1.0, 11: 1.5})
    # word 5 is a stray anchor, not in anchored_words
    b = rec("b.wav", {10: 0.4, 11: 0.9}, extra=(Anchor(5, 0.1, 1.0),),
            order=1)
    s = starts(build_chain_timeline([a, b], SETTINGS))
    assert s["b.wav"] == pytest.approx(0.6, abs=1e-3)
    stray_only = rec("c.wav", {5: 0.2}, first=5, anchored=[], order=2)
    c_in = rec("d.wav", {5: 0.3}, first=1, anchored=[], order=3)
    result = build_chain_timeline([a, stray_only, c_in], SETTINGS)
    assert {c.recording_file for c in result.unknown_clips} == {"c.wav", "d.wav"}


def test_placed_fragment_without_anchored_words_is_unknown():
    frag = rec("f.wav", {3: 0.5}, anchored=[])
    result = build_chain_timeline([frag], SETTINGS)
    assert result.clips == ()
    assert [c.recording_file for c in result.unknown_clips] == ["f.wav"]


def test_unknown_status_goes_to_unknown_clips():
    u = rec("u.wav", {10: 1.0}, status="unknown")
    a = rec("a.wav", {10: 1.0}, first=11)
    result = build_chain_timeline([u, a], SETTINGS)
    assert [c.recording_file for c in result.unknown_clips] == ["u.wav"]
    assert starts(result) == {"a.wav": 0.0}


def test_zero_duration_is_unknown():
    z = rec("z.wav", {10: 1.0}, duration=0.0)
    result = build_chain_timeline([z], SETTINGS)
    assert result.clips == ()
    assert len(result.unknown_clips) == 1 and len(result.warnings) == 1


def test_recording_sharing_no_word_is_unknown_with_join_pending_reason():
    a = rec("a.wav", {10: 1.0})
    b = rec("b.wav", {50: 1.0})
    result = build_chain_timeline([a, b], SETTINGS)
    assert starts(result) == {"a.wav": 0.0}
    assert [c.recording_file for c in result.unknown_clips] == ["b.wav"]
    assert "join" in result.warnings[0] and "b.wav" in result.warnings[0]


def test_processing_order_first_word_then_order_key_then_name():
    late = rec("a_late.wav", {10: 1.0, 12: 2.0}, first=12, order=0)
    early = rec("z_early.wav", {10: 1.0, 12: 2.0}, first=10, order=9)
    s = starts(build_chain_timeline([late, early], SETTINGS))
    assert s["z_early.wav"] == 0.0 and s["a_late.wav"] == 0.0
    # identical keys except name: lower name is the root, both kept
    x = rec("x.wav", {10: 1.0}, order=1)
    y = rec("y.wav", {10: 3.0}, order=1)
    s = starts(build_chain_timeline([y, x], SETTINGS))
    assert set(s) == {"x.wav", "y.wav"}
    assert s["y.wav"] == 0.0 and s["x.wav"] == pytest.approx(2.0, abs=1e-3)
    # order_key beats name
    p = rec("p.wav", {10: 1.0}, order=2)
    q = rec("q.wav", {10: 3.0}, order=1)
    s = starts(build_chain_timeline([p, q], SETTINGS))
    assert s["q.wav"] == 0.0 and s["p.wav"] == pytest.approx(2.0, abs=1e-3)


def test_identical_recordings_both_kept():
    a = rec("a.wav", {10: 1.0, 11: 2.0})
    b = rec("b.wav", {10: 1.0, 11: 2.0})
    result = build_chain_timeline([a, b], SETTINGS)
    assert starts(result) == {"a.wav": 0.0, "b.wav": 0.0}


def test_clips_sorted_by_start_then_name():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, order=0)
    b = rec("b.wav", {20: 0.5}, order=1)
    c = rec("c.wav", {10: 1.0}, order=2)
    result = build_chain_timeline([c, b, a], SETTINGS)
    keys = [(x.timeline_start, x.recording_file) for x in result.clips]
    assert keys == sorted(keys)


def test_deterministic_and_inputs_not_mutated():
    inputs = [rec("a.wav", {10: 1.0}), rec("b.wav", {10: 2.0}, order=1)]
    snapshot = list(inputs)
    first = build_chain_timeline(inputs, SETTINGS)
    second = build_chain_timeline(inputs, SETTINGS)
    assert first == second
    assert inputs == snapshot


def test_empty_input():
    result = build_chain_timeline([], SETTINGS)
    assert result == ChainResult((), (), (), ())
