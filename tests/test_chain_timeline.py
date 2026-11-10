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
    a = rec("a.wav", {10: 0.1}, order=0)
    b = rec("b.wav", {10: 0.7}, order=1)  # raw start 0.1 - 0.7 = -0.6
    s = starts(build_chain_timeline([a, b], SETTINGS))
    assert min(s.values()) == 0.0
    assert s["b.wav"] == 0.0
    assert s["a.wav"] == 0.6
    assert s["a.wav"] - s["b.wav"] == 0.6


def test_recording_without_anchors_is_unknown_not_error():
    a = rec("a.wav", {10: 1.0})
    empty = ChainInput(evidence("e.wav", 5, 6, ()), (), 10.0, 0.0, 10.0, 0, "")
    result = build_chain_timeline([a, empty], SETTINGS)
    assert [c.recording_file for c in result.clips] == ["a.wav"]
    assert [c.recording_file for c in result.unknown_clips] == ["e.wav"]
    assert result.unknown_clips[0].reason == "unknown"
    assert len(result.warnings) == 1 and "e.wav" in result.warnings[0]


def test_stray_segment_anchors_are_ignored_for_alignment():
    # word 5 is in A's anchored words but only a stray anchor in B: if the
    # anchored_words filter were missing, word 5 would be the smallest shared
    # word and B would start at 0.2 - 0.1 = 0.1 instead of 0.6.
    a = rec("a.wav", {5: 0.2, 10: 1.0, 11: 1.5}, order=0)
    b = rec("b.wav", {10: 0.4, 11: 0.9}, extra=(Anchor(5, 0.1, 1.0),), order=1)
    assert b.evidence.anchored_words == (10, 11)
    s = starts(build_chain_timeline([a, b], SETTINGS))
    assert s["b.wav"] == pytest.approx(0.6, abs=1e-3)


def test_recordings_with_only_stray_anchors_are_unknown():
    a = rec("a.wav", {10: 1.0, 11: 1.5})
    stray_only = rec("c.wav", {5: 0.2}, first=5, anchored=[], order=2)
    result = build_chain_timeline([a, stray_only], SETTINGS)
    assert [c.recording_file for c in result.unknown_clips] == ["c.wav"]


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


def test_processing_order_first_word_decides_root():
    # z has the lower first word, so it is the root even though its name and
    # order_key sort later; a_late is then aligned on word 12: 0 + 2.0 - 1.0.
    late = rec("a_late.wav", {12: 1.0}, first=12, order=0)
    early = rec("z_early.wav", {10: 0.5, 12: 2.0}, first=10, order=9)
    s = starts(build_chain_timeline([late, early], SETTINGS))
    assert s["z_early.wav"] == 0.0
    assert s["a_late.wav"] == pytest.approx(1.0, abs=1e-3)


def _trio(first_name, second_name, first_key, second_key):
    """Two root candidates that agree on word 10 but differ on word 20, plus c.

    c shares only word 20, so its start depends on which candidate was
    processed (and placed) first: 2.0 - 0.5 = 1.5 via x, 3.0 - 0.5 = 2.5 via y.
    """
    x = rec(first_name, {10: 1.0, 20: 2.0}, order=first_key)
    y = rec(second_name, {10: 1.0, 20: 3.0}, order=second_key)
    c = rec("c.wav", {20: 0.5}, first=11, order=0)
    return starts(build_chain_timeline([c, y, x], SETTINGS))


def test_processing_order_order_key_beats_name():
    # "z" has the lower order_key, so it is processed (and rooted) first.
    assert _trio("z.wav", "a.wav", 1, 2)["c.wav"] == pytest.approx(1.5, abs=1e-3)


def test_processing_order_name_breaks_remaining_ties():
    assert _trio("b.wav", "a.wav", 1, 1)["c.wav"] == pytest.approx(2.5, abs=1e-3)
    assert _trio("a.wav", "b.wav", 1, 1)["c.wav"] == pytest.approx(1.5, abs=1e-3)


def test_processing_order_first_word_beats_order_key():
    x = rec("x.wav", {10: 1.0, 20: 2.0}, first=10, order=5)
    y = rec("y.wav", {10: 1.0, 20: 3.0}, first=9, order=0)
    c = rec("c.wav", {20: 0.5}, first=11, order=0)
    s = starts(build_chain_timeline([c, x, y], SETTINGS))
    assert s["c.wav"] == pytest.approx(2.5, abs=1e-3)  # via y (lower first word)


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


def test_alignment_uses_smallest_shared_word_not_first_anchor():
    a = rec("a.wav", {10: 1.0, 11: 1.5, 12: 2.0}, order=0)
    b = rec("b.wav", {9: 0.1, 11: 0.9, 12: 1.4}, first=10, order=1)
    s = starts(build_chain_timeline([a, b], SETTINGS))
    assert s["b.wav"] == pytest.approx(0.6, abs=1e-3)


def test_chain_of_takes_aligns_each_on_its_own_reference():
    a = rec("a.wav", {10: 1.0}, order=0)
    b = rec("b.wav", {10: 0.5, 20: 1.5}, order=1)  # start 0.5
    c = rec("c.wav", {20: 0.25}, first=20, order=2)  # shares only with b
    s = starts(build_chain_timeline([a, b, c], SETTINGS))
    assert s["a.wav"] == 0.0
    assert s["b.wav"] == pytest.approx(0.5, abs=1e-3)
    assert s["c.wav"] == pytest.approx(1.75, abs=1e-3)


def test_duplicate_anchors_keep_smallest_recording_time():
    a = rec("a.wav", {10: 1.0}, order=0)
    b = rec("b.wav", {10: 0.4}, order=1,
            extra=(Anchor(10, 0.9, 1.0), Anchor(10, 0.7, 1.0)))
    s = starts(build_chain_timeline([a, b], SETTINGS))
    assert s["b.wav"] == pytest.approx(0.6, abs=1e-3)


def test_placed_recording_without_first_word_does_not_crash():
    ev = evidence("n.wav", None, None, (10,))
    odd = ChainInput(ev, (Anchor(10, 0.5, 1.0),), 10.0, 0.0, 10.0, 0.0, "")
    a = rec("a.wav", {10: 1.0})
    result = build_chain_timeline([odd, a], SETTINGS)
    assert starts(result)["a.wav"] == 0.0
    assert starts(result)["n.wav"] == pytest.approx(0.5, abs=1e-3)


def test_reference_is_earliest_processed_not_most_shared_words():
    a = rec("a.wav", {10: 1.0, 30: 2.0}, order=0)
    b = rec("b.wav", {10: 0.5, 20: 1.0, 21: 2.0}, first=11, order=1)  # start 0.5
    c = rec("c.wav", {30: 0.5, 20: 0.4, 21: 1.4}, first=40, order=2)
    # c shares 1 word with a and 2 with b.  Earliest (a): 2.0 - 0.5 = 1.5.
    # Most shared words (b), smallest shared word 20: 0.5 + 1.0 - 0.4 = 1.1.
    s = starts(build_chain_timeline([a, b, c], SETTINGS))
    assert s["c.wav"] == pytest.approx(1.5, abs=1e-3)
