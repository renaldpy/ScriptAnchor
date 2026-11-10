"""Rule scoring counts (D11) on small hand-built timelines."""
from __future__ import annotations

import pytest

from engine.timeline_rules import (
    RecordingFacts,
    RuleScores,
    RuleSettings,
    ScoredClip,
    score_timeline,
)


def facts(first, last, anchors, ss=0.0, se=10.0, dur=10.0):
    return RecordingFacts(first, last, dict(anchors), ss, se, dur)


def clip(name, start, end=None, unknown=False):
    return ScoredClip(name, start, start + 10.0 if end is None else end, unknown)


def score(clips, fx, settings=RuleSettings()):
    return score_timeline(clips, fx, set(fx), settings)


def test_counts_script_order_break():
    fx = {
        "a": facts(1, 5, {1: 0, 5: 4}),
        "b": facts(10, 15, {10: 0, 15: 4}),
        "c": facts(6, 9, {6: 0, 9: 3}),
    }
    r = score([clip("a", 0), clip("b", 20), clip("c", 40)], fx)
    assert r.script_order_breaks == 1


def test_script_order_uses_speech_start_not_file_start():
    fx = {
        "a": facts(10, 15, {10: 8}, ss=8.0),
        "b": facts(1, 5, {1: 0}, ss=0.0),
    }
    r = score([clip("a", 0), clip("b", 3)], fx)
    assert r.script_order_breaks == 0


def test_overlapping_script_ranges_are_not_breaks():
    fx = {"a": facts(5, 10, {5: 0}), "b": facts(1, 7, {1: 0})}
    assert score([clip("a", 0), clip("b", 50)], fx).script_order_breaks == 0


def test_takes_aligned_within_tolerance():
    fx = {
        "a": facts(5, 5, {5: 2.0}),
        "b": facts(5, 5, {5: 2.2}),
        "c": facts(20, 20, {20: 1.0}),
        "d": facts(20, 20, {20: 3.0}),
    }
    clips = [clip("a", 0), clip("b", 0), clip("c", 100), clip("d", 100)]
    r = score(clips, fx)
    assert (r.takes_total, r.takes_aligned) == (2, 1)


def test_take_alignment_uses_smallest_shared_word():
    # Shared words 5 and 8; each side lists a non-shared or larger word first.
    # Word 5 aligns (2.0 vs 2.0); the first anchor of either side would not.
    fx = {
        "a": facts(5, 9, {9: 7.0, 8: 6.0, 5: 2.0}),
        "b": facts(5, 8, {8: 9.0, 7: 1.0, 5: 2.0}),
    }
    r = score([clip("a", 0), clip("b", 0)], fx)
    assert (r.takes_total, r.takes_aligned) == (1, 1)


def test_take_misaligned_on_smallest_word_even_if_larger_word_aligns():
    fx = {
        "a": facts(5, 9, {9: 7.0, 8: 6.0, 5: 2.0}),
        "b": facts(5, 8, {8: 6.0, 7: 1.0, 5: 4.0}),
    }
    r = score([clip("a", 0), clip("b", 0)], fx)
    assert (r.takes_total, r.takes_aligned) == (1, 0)


def test_take_pairs_never_pair_a_clip_with_itself():
    fx = {"a": facts(5, 9, {5: 0})}
    assert score([clip("a", 0)], fx).takes_total == 0


def test_speech_start_tie_is_deterministic_and_input_order_independent():
    fx = {"a": facts(10, 12, {10: 0}), "b": facts(1, 3, {1: 0})}
    r1 = score([clip("a", 0), clip("b", 0)], fx)
    r2 = score([clip("b", 0), clip("a", 0)], fx)
    assert r1 == r2
    assert r1.script_order_breaks == 1  # a sorts first by name, b is before it


def test_silent_clip_sorts_by_file_start():
    # Silent "s" (speech_start=9) must sort at file start 0, before "t" at 5.
    fx = {
        "s": facts(10, 12, {10: 0}, ss=9.0, se=9.0),
        "t": facts(1, 3, {1: 0}, ss=0.0, se=4.0),
    }
    assert score([clip("s", 0), clip("t", 5)], fx).script_order_breaks == 1
    fx2 = {"s": facts(1, 3, {1: 0}, ss=9.0, se=9.0),
           "t": facts(10, 12, {10: 0}, ss=0.0, se=4.0)}
    assert score([clip("s", 0), clip("t", 5)], fx2).script_order_breaks == 0


def test_recording_appearing_twice():
    fx = {"a": facts(5, 9, {5: 2.0})}
    clips = [clip("a", 0), clip("a", 0.2), clip("a", 50, 55)]
    r = score_timeline(clips, fx, {"a", "b"})
    assert (r.placed_or_listed, r.unaccounted) == (1, 1)
    assert r.takes_total == 3 and r.takes_aligned == 1
    assert r.whole_files is False  # the 5 s clip is trimmed
    ok = score_timeline(clips[:2], fx, {"a"})
    assert (ok.takes_total, ok.takes_aligned, ok.whole_files) == (1, 1, True)


def test_speech_start_tie_with_shared_word_is_input_order_independent():
    fx = {"a": facts(5, 9, {5: 0}), "b": facts(5, 9, {5: 0}),
          "c": facts(20, 22, {20: 0})}
    cl = [clip("c", 10), clip("b", 0), clip("a", 0)]
    assert score(cl, fx) == score(list(reversed(cl)), fx)
    assert score(cl, fx).takes_total == 1


def test_tightened_join_not_applied_when_predecessor_silent():
    fx = {
        "p": facts(1, 5, {1: 0}, ss=8.0, se=8.0),
        "b": facts(6, 10, {6: 1}, ss=1.0),
    }
    tight = RuleSettings(tighten_pause=0.5)
    off = [clip("p", 0), clip("b", 7.5)]  # fake interval would match
    assert score(off, fx, tight).joins_on_time == 0
    butt = [clip("p", 0), clip("b", 10)]
    r = score(butt, fx, tight)
    assert (r.joins_total, r.joins_on_time) == (1, 1)


def test_tightened_join_not_applied_when_join_clip_silent():
    fx = {
        "p": facts(1, 5, {1: 0}, se=8.0),
        "b": facts(6, 10, {6: 1}, ss=1.0, se=1.0),
    }
    tight = RuleSettings(tighten_pause=0.5)
    assert score([clip("p", 0), clip("b", 7.5)], fx, tight).joins_on_time == 0
    assert score([clip("p", 0), clip("b", 10)], fx, tight).joins_on_time == 1


def test_take_pair_is_not_join_or_break():
    fx = {"a": facts(5, 9, {5: 0}), "b": facts(5, 9, {5: 0})}
    r = score([clip("a", 0), clip("b", 0)], fx)
    assert (r.joins_total, r.script_order_breaks) == (0, 0)


def join_facts():
    return {"p": facts(1, 5, {1: 0, 5: 4}), "b": facts(6, 10, {6: 0, 10: 4})}


def test_join_butt_counts_on_time():
    r = score([clip("p", 0), clip("b", 10)], join_facts())
    assert (r.joins_total, r.joins_on_time) == (1, 1)


def test_join_five_seconds_late_not_on_time():
    r = score([clip("p", 0), clip("b", 15)], join_facts())
    assert (r.joins_total, r.joins_on_time) == (1, 0)


def test_join_tightened_pause_counts_with_setting():
    fx = {
        "p": facts(1, 5, {1: 0}, se=8.0),
        "b": facts(6, 10, {6: 1}, ss=1.0),
    }
    clips = [clip("p", 0), clip("b", 7.5)]
    assert score(clips, fx).joins_on_time == 0
    tight = score(clips, fx, RuleSettings(tighten_pause=0.5))
    assert (tight.joins_total, tight.joins_on_time) == (1, 1)


def test_join_predecessor_is_largest_last_word_not_latest_end():
    fx = {
        "p1": facts(6, 8, {6: 0, 8: 2}),
        "p2": facts(1, 3, {1: 0, 3: 2}),
        "b": facts(9, 12, {9: 0}),
    }
    clips = [clip("p1", 0), clip("p2", 5), clip("b", 10)]
    r = score(clips, fx)
    assert (r.joins_total, r.joins_on_time) == (1, 1)


def test_join_without_predecessor_not_counted():
    fx = {"a": facts(5, 9, {5: 0}), "b": facts(1, 3, {1: 0})}
    assert score([clip("a", 0), clip("b", 30)], fx).joins_total == 0


def test_unrelated_speech_overlap_counted():
    fx = {"a": facts(1, 2, {1: 0}), "b": facts(30, 31, {30: 0})}
    r = score([clip("a", 0), clip("b", 5)], fx)
    assert r.unrelated_speech_overlaps == 1


def test_overlap_within_tolerance_and_related_pairs_not_counted():
    fx = {"a": facts(1, 2, {1: 0}), "b": facts(30, 31, {30: 0}),
          "c": facts(1, 2, {1: 0})}
    assert score([clip("a", 0), clip("b", 9.97)], {k: fx[k] for k in "ab"}
                 ).unrelated_speech_overlaps == 0
    assert score([clip("a", 0), clip("c", 5)], {k: fx[k] for k in "ac"}
                 ).unrelated_speech_overlaps == 0


def test_silent_recording_has_no_spoken_interval():
    fx = {"a": facts(1, 2, {1: 0}), "b": facts(30, 31, {30: 0}, ss=4.0, se=4.0)}
    assert score([clip("a", 0), clip("b", 0)], fx).unrelated_speech_overlaps == 0


def test_missing_recording_counted_as_unaccounted():
    fx = {"a": facts(1, 2, {1: 0}), "b": facts(3, 4, {3: 0})}
    clips = [clip("a", 0), clip("b", 20, unknown=True), clip("zzz", 40)]
    r = score_timeline(clips, fx, {"a", "b", "c"})
    assert (r.placed_or_listed, r.unaccounted) == (2, 1)


def test_whole_files_false_when_trimmed_or_longer():
    fx = {"a": facts(1, 2, {1: 0})}
    assert score([clip("a", 0, 8)], fx).whole_files is False
    assert score([clip("a", 0, 12)], fx).whole_files is False
    assert score([clip("a", 0, 10.03)], fx).whole_files is True


def test_whole_files_checks_unknown_clips_too():
    fx = {"a": facts(1, 2, {1: 0})}
    assert score([clip("a", 0, 5, unknown=True)], fx).whole_files is False


def test_unknown_clips_excluded_from_rules():
    fx = {"a": facts(5, 9, {5: 0}), "u": facts(5, 9, {5: 0}),
          "v": facts(1, 2, {1: 0})}
    clips = [clip("a", 0), clip("u", 0, unknown=True), clip("v", 3, unknown=True)]
    r = score(clips, fx)
    assert (r.takes_total, r.unrelated_speech_overlaps, r.joins_total,
            r.script_order_breaks) == (0, 0, 0, 0)
    assert r.placed_or_listed == 3


def test_clips_without_facts_skipped():
    fx = {"a": facts(5, 9, {5: 0})}
    r = score_timeline([clip("a", 0), clip("x", 0, 3)], fx, {"a", "x"})
    assert r.placed_or_listed == 2 and r.whole_files is True
    assert r.takes_total == 0 and r.unrelated_speech_overlaps == 0


def test_empty_timeline():
    r = score_timeline([], {}, [])
    assert r == RuleScores(0, 0, 0, 0, 0, 0, 0, True, 0)


@pytest.mark.parametrize("kw", [
    {"take_tolerance": -1.0}, {"join_tolerance": float("nan")},
    {"speech_overlap_tolerance": float("inf")}, {"duration_tolerance": -0.1},
    {"tighten_pause": -1.0},
])
def test_settings_validation_names_setting(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        score([], {}, RuleSettings(**kw))


def test_deterministic_and_no_mutation():
    fx = {"a": facts(1, 5, {1: 0}), "b": facts(6, 9, {6: 0}),
          "c": facts(1, 5, {1: 0})}
    clips = [clip("b", 12), clip("a", 0), clip("c", 1)]
    before = (list(clips), {k: dict(v.anchors) for k, v in fx.items()})
    r1, r2 = score(clips, fx), score(list(reversed(clips)), fx)
    assert r1 == r2
    assert (clips, {k: dict(v.anchors) for k, v in fx.items()}) == before
