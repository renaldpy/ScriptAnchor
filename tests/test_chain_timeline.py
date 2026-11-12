"""Placement, roots and take alignment (D28 part 1)."""
from __future__ import annotations

import pytest

from engine.chain_timeline import (
    ChainInput,
    ChainResult,
    ChainSettings,
    TimelineBreak,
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
        anchored=None, extra=(), speech=None):
    words = sorted(times)
    anchors = tuple(Anchor(w, times[w], 1.0) for w in words) + tuple(extra)
    ev = evidence(
        name,
        words[0] if first is None and words else first,
        words[-1] if words else None,
        words if anchored is None else anchored,
        status,
    )
    s0, s1 = (0.0, duration) if speech is None else speech
    return ChainInput(ev, anchors, duration, s0, s1, order, name + ".txt")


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


def test_recording_with_nothing_ending_before_it_is_unknown():
    a = rec("a.wav", {10: 1.0, 20: 2.0})
    b = rec("b.wav", {15: 1.0})  # shares no word; a ends at 20, after 15
    result = build_chain_timeline([a, b], SETTINGS)
    assert starts(result) == {"a.wav": 0.0}
    assert [c.recording_file for c in result.unknown_clips] == ["b.wav"]
    assert "nothing to follow" in result.warnings[0] and "b.wav" in result.warnings[0]
    assert result.breaks == ()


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
    short = (0.0, 1.0)  # keep unrelated a and c from overlapping in speech
    a = rec("a.wav", {10: 1.0}, order=0, speech=short)
    b = rec("b.wav", {10: 0.5, 20: 1.5}, order=1, speech=short)  # start 0.5
    c = rec("c.wav", {20: 0.25}, first=20, order=2, speech=short)  # only with b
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


# --- joins and breaks (D12, D13) -------------------------------------------


def test_join_starts_at_predecessor_file_end():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=7.5)
    b = rec("b.wav", {30: 1.0}, order=1)
    s = starts(build_chain_timeline([b, a], SETTINGS))
    assert s == {"a.wav": 0.0, "b.wav": 7.5}


def test_predecessor_is_recording_whose_range_ends_latest_before():
    # c (last word 15) is the root and has the latest file end (30); a (last
    # word 20) is the script-nearest with the earliest end (8).  b must follow
    # a: choosing by file end or by processing order would give 30.
    c = rec("c.wav", {10: 1.0, 15: 1.5}, order=0, duration=30.0, speech=(0.0, 5.0))
    a = rec("a.wav", {10: 1.0, 20: 2.0}, order=1, duration=8.0)
    b = rec("b.wav", {40: 1.0}, order=2, speech=(0.0, 1.0))
    s = starts(build_chain_timeline([b, a, c], SETTINGS))
    assert s["c.wav"] == 0.0 and s["a.wav"] == 0.0
    assert s["b.wav"] == 8.0


def test_predecessor_tie_on_last_word_prefers_later_file_end():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, order=0, duration=8.0)
    c = rec("c.wav", {10: 1.0, 20: 2.0}, order=1, duration=30.0)
    b = rec("b.wav", {40: 1.0}, order=2)
    s = starts(build_chain_timeline([b, c, a], SETTINGS))
    assert s["b.wav"] == 30.0


def test_predecessor_must_end_before_first_word():
    a = rec("a.wav", {10: 1.0}, order=0, duration=5.0)
    x = rec("x.wav", {10: 1.0, 60: 2.0}, order=1, duration=50.0,
            speech=(0.0, 5.0))  # file ends after b
    b = rec("b.wav", {40: 1.0}, order=2, speech=(0.0, 1.0))
    s = starts(build_chain_timeline([a, x, b], SETTINGS))
    assert s["b.wav"] == 5.0


def test_skipped_master_words_emit_break_with_range():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=7.5)
    b = rec("b.wav", {25: 1.0, 26: 1.5}, order=1)
    result = build_chain_timeline([a, b], SETTINGS)
    assert result.breaks == (TimelineBreak(7.5, 21, 24),)


def test_skipped_words_add_no_timeline_time():
    a = rec("a.wav", {10: 1.0}, duration=7.5)
    b = rec("b.wav", {1224: 1.0}, order=1)
    result = build_chain_timeline([a, b], SETTINGS)
    assert starts(result)["b.wav"] == 7.5
    assert result.breaks == (TimelineBreak(7.5, 11, 1223),)


def test_adjacent_words_emit_no_break():
    a = rec("a.wav", {19: 1.0, 20: 2.0})
    b = rec("b.wav", {21: 1.0}, order=1)
    result = build_chain_timeline([a, b], SETTINGS)
    assert starts(result)["b.wav"] == 10.0
    assert result.breaks == ()


def test_take_emits_no_break():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, order=0)
    b = rec("b.wav", {20: 0.5, 30: 1.0}, first=20, order=1)  # skips words 21..
    assert build_chain_timeline([a, b], SETTINGS).breaks == ()


def test_breaks_shift_with_the_origin_shift():
    a = rec("a.wav", {10: 0.1}, order=0)
    b = rec("b.wav", {10: 0.7}, order=1, duration=12.0)  # raw start -0.6, end 11.4
    c = rec("c.wav", {50: 1.0}, order=2)  # joins after b (tie on 10, later end)
    result = build_chain_timeline([a, b, c], SETTINGS)
    s = starts(result)
    assert s["b.wav"] == 0.0 and s["c.wav"] == 12.0
    assert result.breaks == (TimelineBreak(12.0, 11, 49),)


def test_chain_of_three_joins_with_sorted_breaks():
    a = rec("a.wav", {10: 1.0}, duration=5.0)
    b = rec("b.wav", {20: 1.0}, order=1, duration=6.0)
    c = rec("c.wav", {30: 1.0}, order=2, duration=7.0)
    result = build_chain_timeline([c, b, a], SETTINGS)
    assert starts(result) == {"a.wav": 0.0, "b.wav": 5.0, "c.wav": 11.0}
    assert result.breaks == (TimelineBreak(5.0, 11, 19), TimelineBreak(11.0, 21, 29))


def test_take_can_align_against_a_recording_placed_by_a_join():
    a = rec("a.wav", {10: 1.0}, duration=5.0)
    b = rec("b.wav", {20: 1.0, 21: 1.5}, order=1, duration=6.0)  # joined at 5.0
    c = rec("c.wav", {21: 0.25}, first=21, order=2)  # shares 21 with b only
    s = starts(build_chain_timeline([a, b, c], SETTINGS))
    assert s["b.wav"] == 5.0
    assert s["c.wav"] == pytest.approx(6.25, abs=1e-3)


def test_recording_without_first_word_cannot_join():
    a = rec("a.wav", {10: 1.0})
    odd = ChainInput(evidence("n.wav", None, None, (50,)),
                     (Anchor(50, 0.5, 1.0),), 10.0, 0.0, 10.0, 0.0, "")
    result = build_chain_timeline([a, odd], SETTINGS)
    assert starts(result) == {"a.wav": 0.0}
    assert [c.recording_file for c in result.unknown_clips] == ["n.wav"]
    assert "n.wav" in result.warnings[0]
    assert result.breaks == ()


def test_joins_are_deterministic_and_do_not_mutate_inputs():
    inputs = [rec("a.wav", {10: 1.0}), rec("b.wav", {30: 1.0}, order=1)]
    snapshot = list(inputs)
    assert build_chain_timeline(inputs, SETTINGS) == build_chain_timeline(inputs, SETTINGS)
    assert inputs == snapshot


# --- tightening and speech guard (D28 part 2) ------------------------------

TIGHT = ChainSettings(tighten_pause=0.5)


def _join_pair(p_speech=(1.0, 8.0), b_speech=(2.0, 9.0)):
    a = rec("a.wav", {10: 1.0, 20: 2.0}, speech=p_speech)
    b = rec("b.wav", {30: 1.0}, order=1, speech=b_speech)
    return [a, b]


def test_default_does_not_overlap_files():
    s = starts(build_chain_timeline(_join_pair(), SETTINGS))
    assert s["b.wav"] == 10.0  # P.start + P.duration


def test_tighten_overlaps_only_silent_edges():
    s = starts(build_chain_timeline(_join_pair(), TIGHT))
    assert s["b.wav"] == pytest.approx(6.5, abs=1e-3)
    assert s["b.wav"] < 10.0  # the files overlap
    # B's first spoken word starts 0.5 s after A's last spoken word.
    assert s["b.wav"] + 2.0 == pytest.approx(s["a.wav"] + 8.0 + 0.5, abs=1e-3)
    assert build_chain_timeline(_join_pair(), TIGHT).warnings == ()


def test_tighten_pause_negative_is_rejected():
    with pytest.raises(ValueError, match="tighten_pause"):
        build_chain_timeline(_join_pair(), ChainSettings(tighten_pause=-0.1))


def test_tighten_pause_none_equals_default_butt_join():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=7.5)
    b = rec("b.wav", {30: 1.0}, order=1)
    assert build_chain_timeline([b, a], ChainSettings(tighten_pause=None)) ==         build_chain_timeline([b, a], SETTINGS)


def test_tightening_never_lengthens_a_gap():
    inputs = _join_pair(p_speech=(1.0, 9.8), b_speech=(0.0, 10.0))
    # natural gap 0.2 s < 0.5 s: stays a butt-join
    assert starts(build_chain_timeline(inputs, TIGHT))["b.wav"] == 10.0


def test_tightening_does_not_touch_takes():
    a = rec("a.wav", {10: 1.0, 11: 1.5}, order=0, speech=(0.5, 9.0))
    b = rec("b.wav", {10: 0.4, 11: 0.9}, order=1, speech=(0.2, 9.0))
    s = starts(build_chain_timeline([a, b], TIGHT))
    assert s["b.wav"] == pytest.approx(0.6, abs=1e-3)


def test_join_after_predecessor_without_speech_falls_back_to_butt_join():
    inputs = _join_pair(p_speech=(4.0, 4.0))
    assert starts(build_chain_timeline(inputs, TIGHT))["b.wav"] == 10.0


def _scenario(c_speech=(0.0, 5.0), b_speech=(0.0, 10.0)):
    """c (root, unrelated to b); a joins at 10; b is a take of a placed at 3.0."""
    c = rec("c.wav", {10: 1.0}, order=0, speech=c_speech)
    a = rec("a.wav", {20: 1.0, 21: 2.0}, order=1)
    b = rec("b.wav", {20: 8.0, 21: 9.0}, order=2, speech=b_speech)
    return [b, a, c]


def test_unrelated_speech_never_overlaps_after_placement():
    result = build_chain_timeline(_scenario(), SETTINGS)
    s = starts(result)
    assert s["b.wav"] == pytest.approx(5.0, abs=1e-3)  # c's speech ends at 5.0
    assert len(result.warnings) == 1
    assert "b.wav" in result.warnings[0] and "2.000" in result.warnings[0]
    assert "c.wav" in result.warnings[0]


def test_take_moved_by_guard_says_alignment_was_given_up():
    warning = build_chain_timeline(_scenario(), SETTINGS).warnings[0]
    assert "take" in warning and "alignment" in warning


def test_takes_of_same_lines_are_exempt_from_speech_guard():
    a = rec("a.wav", {10: 1.0, 11: 1.5}, order=0)
    b = rec("b.wav", {10: 0.4, 11: 0.9}, order=1)
    result = build_chain_timeline([a, b], SETTINGS)
    assert starts(result)["b.wav"] == pytest.approx(0.6, abs=1e-3)
    assert result.warnings == ()


def test_guard_ignores_overlap_within_tolerance_but_not_beyond():
    inside = build_chain_timeline(_scenario(c_speech=(0.0, 3.0005)), SETTINGS)
    assert starts(inside)["b.wav"] == pytest.approx(3.0, abs=1e-3)
    assert inside.warnings == ()
    beyond = build_chain_timeline(_scenario(c_speech=(0.0, 3.002)), SETTINGS)
    assert starts(beyond)["b.wav"] == pytest.approx(3.002, abs=1e-3)


def test_recording_without_spoken_interval_neither_moves_nor_blocks():
    # c has no speech: it blocks nobody, so b stays at 3.0
    result = build_chain_timeline(_scenario(c_speech=(5.0, 5.0)), SETTINGS)
    assert starts(result)["b.wav"] == pytest.approx(3.0, abs=1e-3)
    assert result.warnings == ()
    # b has no speech: it does not move
    result = build_chain_timeline(_scenario(b_speech=(0.0, 0.0)), SETTINGS)
    assert starts(result)["b.wav"] == pytest.approx(3.0, abs=1e-3)
    assert result.warnings == ()


def _iterating():
    c = rec("c.wav", {10: 1.0}, order=0, speech=(0.0, 4.0))
    d = rec("d.wav", {15: 1.0}, order=1, speech=(0.0, 6.0))  # joins at 10
    e = rec("e.wav", {15: 0.0}, order=2, speech=(6.0, 9.0))  # take of d at 11
    a = rec("a.wav", {30: 1.0, 31: 2.0}, order=3)  # joins after e at 21
    b = rec("b.wav", {30: 9.0}, order=4, speech=(0.0, 3.0))  # take, raw 13
    return [b, a, e, d, c]


def test_guard_iterates_until_no_conflict():
    result = build_chain_timeline(_iterating(), SETTINGS)
    s = starts(result)
    # raw 13 -> past d (16) -> now meets e (speech 17..20) -> 20
    assert s["b.wav"] == pytest.approx(20.0, abs=1e-3)
    assert len(result.warnings) == 1
    assert "d.wav" in result.warnings[0] and "e.wav" in result.warnings[0]


def _join_conflict():
    a = rec("a.wav", {10: 1.0}, order=0)
    z = rec("z.wav", {10: 1.0, 60: 2.0}, order=1, duration=30.0)  # take, ends after b
    b = rec("b.wav", {50: 0.5, 51: 1.0}, order=2)  # joins at 10, speech clash with z
    c = rec("c.wav", {51: 0.0}, first=51, order=3)  # aligned on b's word 51
    return [c, b, z, a]


def test_join_moved_by_guard_warns_and_break_uses_final_start():
    result = build_chain_timeline(_join_conflict(), SETTINGS)
    assert starts(result)["b.wav"] == pytest.approx(30.0, abs=1e-3)
    warning = result.warnings[0]
    assert "join" in warning and "20.000" in warning and "z.wav" in warning
    assert result.breaks == (TimelineBreak(30.0, 11, 49),)


def test_later_take_aligns_against_final_start_of_moved_recording():
    s = starts(build_chain_timeline(_join_conflict(), SETTINGS))
    # b's final start 30 + 1.0 - 0.0; the pre-guard start 10 would give 11
    # (which the guard would then push to 30, not 31)
    assert s["c.wav"] == pytest.approx(31.0, abs=1e-3)


def test_break_time_is_the_tightened_start():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, speech=(1.0, 8.0))
    b = rec("b.wav", {30: 1.0}, order=1, speech=(2.0, 9.0))
    result = build_chain_timeline([a, b], TIGHT)
    assert result.breaks == (TimelineBreak(6.5, 21, 29),)


def test_tightened_guard_is_deterministic_and_does_not_mutate():
    inputs = _iterating()
    snapshot = list(inputs)
    assert build_chain_timeline(inputs, TIGHT) == build_chain_timeline(inputs, TIGHT)
    assert inputs == snapshot


# ---- Task 8: unknown recordings last (D16) ----

from engine.recording_evidence import CandidateSpan  # noqa: E402


def unk(name, order=0.0, duration=10.0, candidates=(), status="unknown"):
    ev = RecordingEvidence(
        recording_file=name, status=status, first_word=None, last_word=None,
        anchored_words=(), ignored_segments=(), candidates=tuple(candidates),
        reason="tied",
    )
    return ChainInput(ev, (), duration, 0.0, duration, order, name + ".txt")


def unknown_starts(result):
    return [(c.recording_file, c.timeline_start) for c in result.unknown_clips]


def test_unknown_start_after_last_placed_end():
    a = rec("a.wav", {10: 0.1}, order=0)
    b = rec("b.wav", {10: 0.7}, order=1, duration=4.0)  # negative shift of 0.6
    result = build_chain_timeline([a, unk("u.wav"), b], SETTINGS)
    last_end = max(c.timeline_end for c in result.clips)
    assert last_end == 10.6
    assert unknown_starts(result) == [("u.wav", last_end)]


def test_unknown_are_back_to_back_in_recording_order():
    a = rec("a.wav", {10: 1.0}, duration=5.0)
    inputs = [unk("z.wav", 1, 2.0), unk("b.wav", 2, 3.0),
              unk("a2.wav", 1, 4.0), a]
    result = build_chain_timeline(inputs, SETTINGS)
    assert unknown_starts(result) == [
        ("a2.wav", 5.0), ("z.wav", 9.0), ("b.wav", 11.0)]


def test_unknown_keep_reason_and_candidates():
    tied = (CandidateSpan(3, 5, 0.9), CandidateSpan(8, 10, 0.9))
    a = rec("a.wav", {10: 1.0})
    result = build_chain_timeline(
        [unk("t.wav", 2, candidates=tied), unk("n.wav", 1), a], SETTINGS)
    assert [e.recording_file for e in result.unknown_entries] == [
        c.recording_file for c in result.unknown_clips] == ["n.wav", "t.wav"]
    entry = result.unknown_entries[1]
    assert entry.candidates == tied
    assert result.warnings[-1] == f"t.wav: unknown, {entry.reason}"
    assert entry.reason == "evidence status is 'unknown'"
    assert all(c.reason == "unknown" for c in result.unknown_clips)


def test_all_unknown_input_starts_at_zero():
    result = build_chain_timeline([unk("b.wav", 1, 2.0), unk("a.wav", 0, 3.0)],
                                  SETTINGS)
    assert result.clips == ()
    assert unknown_starts(result) == [("a.wav", 0.0), ("b.wav", 3.0)]


def test_no_input_gives_empty_result():
    result = build_chain_timeline([], SETTINGS)
    assert (result.clips, result.unknown_clips, result.unknown_entries) == ((), (), ())


def test_zero_duration_unknown_is_clamped_and_does_not_break_chain():
    inputs = [unk("a.wav", 0, 0.0), unk("b.wav", 1, -2.0), unk("c.wav", 2, 4.0)]
    result = build_chain_timeline(inputs, SETTINGS)
    assert unknown_starts(result) == [
        ("a.wav", 0.0), ("b.wav", 0.0), ("c.wav", 0.0)]
    assert [c.timeline_end for c in result.unknown_clips] == [0.0, 0.0, 4.0]


def test_unknown_clips_never_overlap_each_other_or_placed():
    a = rec("a.wav", {10: 1.0, 11: 2.0}, duration=7.0)
    b = rec("b.wav", {10: 0.5}, order=1, duration=9.0)
    result = build_chain_timeline(
        [unk("u1.wav", 0, 3.0), a, unk("u2.wav", 1, 2.5), b], SETTINGS)
    placed_end = max(c.timeline_end for c in result.clips)
    assert all(c.timeline_start >= placed_end for c in result.unknown_clips)
    u = result.unknown_clips
    assert all(x.timeline_end <= y.timeline_start for x, y in zip(u, u[1:]))


def test_unknown_order_independent_of_input_order():
    items = [unk("c.wav", 1), unk("a.wav", 1), unk("b.wav", 0),
             rec("p.wav", {10: 1.0})]
    first = build_chain_timeline(items, SETTINGS)
    second = build_chain_timeline(list(reversed(items)), SETTINGS)
    assert first == second
    assert [c.recording_file for c in first.unknown_clips] == [
        "b.wav", "a.wav", "c.wav"]


def test_unknown_placement_is_deterministic_and_does_not_mutate_inputs():
    items = [unk("u.wav", 0, 2.0), rec("p.wav", {10: 1.0})]
    snapshot = list(items)
    assert build_chain_timeline(items, SETTINGS) == build_chain_timeline(items, SETTINGS)
    assert items == snapshot


# --- decision-placed joins and evidence spans (final review items 1, 2) -----


def decided(name, first, last, order=5.0, duration=4.0, speech=None, anchors=()):
    ev = RecordingEvidence(
        recording_file=name, status="placed", first_word=first, last_word=last,
        anchored_words=tuple(a.master_word for a in anchors), ignored_segments=(),
        candidates=(), reason="decision file: position chosen by a person",
        from_decision=True,
    )
    s0, s1 = (0.0, duration) if speech is None else speech
    return ChainInput(ev, tuple(anchors), duration, s0, s1, order, name + ".txt")


def test_decision_without_anchors_joins_after_predecessor_file_end():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=7.5)
    d = decided("d.wav", 21, 23)
    result = build_chain_timeline([d, a], SETTINGS)
    assert starts(result) == {"a.wav": 0.0, "d.wav": 7.5}
    assert result.unknown_clips == ()
    assert result.breaks == ()
    assert result.warnings == (
        "d.wav: placed by a person's decision at words 21-23; no matched word "
        "lies there, joined after a.wav by script position",
    )


def test_decision_join_uses_predecessor_rule_not_processing_order():
    early = rec("e.wav", {5: 1.0, 8: 2.0}, duration=3.0, order=0)
    near = rec("n.wav", {5: 1.0, 15: 2.0}, duration=9.0, order=1)
    late = rec("l.wav", {5: 1.0, 40: 2.0}, duration=50.0, order=2,
               speech=(0.0, 1.0))
    d = decided("d.wav", 30, 30, speech=(0.0, 1.0))
    s = starts(build_chain_timeline([d, late, near, early], SETTINGS))
    assert s["d.wav"] == 9.0  # after n (last word 15), not l (40 >= 30)


def test_decision_join_with_tightening():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=10.0, speech=(0.5, 6.0))
    d = decided("d.wav", 21, 22, speech=(1.0, 3.0))
    s = starts(build_chain_timeline([a, d], ChainSettings(tighten_pause=0.5)))
    assert s["d.wav"] == pytest.approx(5.5, abs=1e-3)  # 0 + 6.0 + 0.5 - 1.0


def test_decision_join_emits_break_for_skipped_words():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=7.5)
    d = decided("d.wav", 1000, 1003)
    result = build_chain_timeline([a, d], SETTINGS)
    assert result.breaks == (TimelineBreak(7.5, 21, 999),)
    assert "words 1000-1003" in result.warnings[0]


def test_decision_join_single_word_says_word():
    a = rec("a.wav", {10: 1.0}, duration=2.0)
    d = decided("d.wav", 11, 11)
    result = build_chain_timeline([a, d], SETTINGS)
    assert "at word 11;" in result.warnings[0]


def test_decision_without_predecessor_stays_unknown_naming_the_decision():
    a = rec("a.wav", {10: 1.0, 20: 2.0})
    d = decided("d.wav", 5, 6)
    result = build_chain_timeline([a, d], SETTINGS)
    assert starts(result) == {"a.wav": 0.0}
    assert [e.recording_file for e in result.unknown_entries] == ["d.wav"]
    reason = result.unknown_entries[0].reason
    assert "decision" in reason and "words 5-6" in reason
    assert "nothing to follow" in reason


def test_decision_alone_is_unknown_not_root():
    result = build_chain_timeline([decided("d.wav", 5, 6)], SETTINGS)
    assert result.clips == ()
    assert "decision" in result.unknown_entries[0].reason


def test_decision_with_anchors_inside_still_aligns_as_take():
    a = rec("a.wav", {10: 1.0, 11: 1.5}, order=0)
    d = decided("d.wav", 10, 11, order=1,
                anchors=(Anchor(10, 0.4, 1.0), Anchor(11, 0.9, 1.0)))
    result = build_chain_timeline([a, d], SETTINGS)
    assert starts(result)["d.wav"] == pytest.approx(0.6, abs=1e-3)
    assert not any("person's decision" in w for w in result.warnings)


def test_non_decision_without_anchors_is_still_unknown():
    a = rec("a.wav", {10: 1.0, 20: 2.0}, duration=7.5)
    plain = ChainInput(evidence("p.wav", 21, 23, ()), (), 4.0, 0.0, 4.0, 5.0, "")
    result = build_chain_timeline([a, plain], SETTINGS)
    assert [c.recording_file for c in result.unknown_clips] == ["p.wav"]
    assert "no usable anchors" in result.unknown_entries[0].reason


def test_unknown_entry_carries_evidence_span_when_evidence_had_one():
    a = rec("a.wav", {10: 1.0, 20: 2.0})
    plain = ChainInput(evidence("p.wav", 21, 23, ()), (), 4.0, 0.0, 4.0, 5.0, "")
    lost = rec("u.wav", {10: 1.0}, status="unknown")
    lost = ChainInput(evidence("u.wav", None, None, (), "unknown"), (), 4.0,
                      0.0, 4.0, 6.0, "")
    entries = {e.recording_file: e
               for e in build_chain_timeline([a, plain, lost], SETTINGS).unknown_entries}
    assert entries["p.wav"].evidence_span == (21, 23)
    assert entries["u.wav"].evidence_span is None


def test_unknown_entry_default_span_is_none():
    from engine.chain_timeline import UnknownEntry
    assert UnknownEntry("x.wav", "why", ()).evidence_span is None
