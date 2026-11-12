"""Tests for engine/chain_report.py (pure text formatting, D15/D25/D26)."""

import random

from engine.audio_clip_planner import make_clip
from engine.chain_report import format_report, likely_best_take
from engine.chain_timeline import ChainResult, TimelineBreak, UnknownEntry
from engine.recording_evidence import CandidateSpan, RecordingEvidence


def clip(name, start, dur=10.0, first=None, last=None):
    return make_clip(name, start, dur, "placed", 0.5, first, last)


def result(clips=(), unknown_clips=(), breaks=(), warnings=(), entries=()):
    return ChainResult(
        clips=tuple(clips),
        unknown_clips=tuple(unknown_clips),
        breaks=tuple(breaks),
        warnings=tuple(warnings),
        unknown_entries=tuple(entries),
    )


def evid(name, ignored=()):
    return RecordingEvidence(
        recording_file=name, status="placed", first_word=0, last_word=5,
        anchored_words=(), ignored_segments=tuple(ignored),
        candidates=(), reason="",
    )


def test_lists_unknown_with_reason_and_tied_candidates():
    entry = UnknownEntry(
        "u.wav", "tied candidates",
        (CandidateSpan(20, 30, 0.9), CandidateSpan(5, 10, 0.9)),
    )
    text = format_report(result(entries=[entry]), [])
    assert "UNKNOWN RECORDINGS" in text
    assert "u.wav" in text and "tied candidates" in text
    assert "words 5-10 (score 0.900)" in text
    assert text.index("words 5-10") < text.index("words 20-30")


def test_lists_ignored_stray_segments():
    text = format_report(result(), [evid("a.wav", (3, 7)), evid("b.wav")])
    assert "IGNORED STRAY SEGMENTS" in text
    assert "a.wav" in text and "3" in text and "7" in text
    assert "b.wav" not in text


def test_lists_breaks_and_warnings():
    r = result(
        breaks=[TimelineBreak(12.5, 40, 55)],
        warnings=["first warning", "second warning"],
    )
    text = format_report(r, [])
    assert "BREAKS" in text and "12.500" in text
    assert "words 40-55 not recorded" in text
    assert "WARNINGS" in text
    assert text.index("first warning") < text.index("second warning")


def test_moved_recordings_only_when_previous_given():
    r = result(
        clips=[clip("same.wav", 5.0), clip("moved.wav", 20.0),
               clip("new.wav", 30.0)],
        unknown_clips=[clip("unk.wav", 0.0)],
    )
    assert "MOVED SINCE PREVIOUS RUN" not in format_report(r, [])
    prev = {"same.wav": 5.0005, "moved.wav": 10.0, "gone.wav": 1.0,
            "unk.wav": 2.0}
    text = format_report(r, [], previous_starts=prev)
    section = text[text.index("MOVED SINCE PREVIOUS RUN"):]
    assert "moved.wav" in section and "10.000" in section and "20.000" in section
    assert "new.wav" in section and "new" in section
    assert "gone.wav" in section and "removed" in section
    assert "unk.wav" in section
    assert "same.wav" not in section


def test_likely_best_take_flags_one_per_group_and_changes_no_clip():
    clips = [
        clip("a.wav", 0, 10, 0, 10), clip("b.wav", 2, 10, 5, 15),
        clip("solo.wav", 100, 10, 50, 60),
        clip("c.wav", 200, 10, 70, 80), clip("d.wav", 201, 10, 70, 80),
        clip("noconf.wav", 300, 10, 90, 99), clip("noconf2.wav", 300, 10, 90, 99),
    ]
    r = result(clips=clips)
    before = repr(r)
    conf = {"a.wav": 0.4, "b.wav": 0.8, "solo.wav": 0.9,
            "c.wav": 0.6, "d.wav": 0.6}
    flags = likely_best_take(r, conf)
    assert repr(r) == before
    assert set(flags) == {c.recording_file for c in clips}
    assert flags["b.wav"] and not flags["a.wav"]
    assert not flags["solo.wav"]
    assert flags["c.wav"] and not flags["d.wav"]
    assert not flags["noconf.wav"] and not flags["noconf2.wav"]


def test_ineligible_clip_never_flagged_even_if_group_has_eligible():
    r = result(clips=[clip("a.wav", 0, 10, 0, 10), clip("b.wav", 1, 10, 0, 10)])
    flags = likely_best_take(r, {"b.wav": 0.1})
    assert flags == {"a.wav": False, "b.wav": True}


def test_none_script_range_never_groups():
    r = result(clips=[clip("a.wav", 0, 10, None, None),
                      clip("b.wav", 0, 10, 0, 10)])
    flags = likely_best_take(r, {"a.wav": 0.9, "b.wav": 0.9})
    assert flags == {"a.wav": False, "b.wav": False}


def test_script_overlap_without_timeline_overlap_is_not_a_group():
    r = result(clips=[clip("a.wav", 0, 10, 0, 10), clip("b.wav", 10, 10, 0, 10)])
    flags = likely_best_take(r, {"a.wav": 0.9, "b.wav": 0.9})
    assert not any(flags.values())


def test_timeline_overlap_without_script_overlap_is_not_a_group():
    r = result(clips=[clip("a.wav", 0, 10, 0, 10), clip("b.wav", 1, 10, 11, 20)])
    flags = likely_best_take(r, {"a.wav": 0.9, "b.wav": 0.9})
    assert not any(flags.values())


def test_group_is_connected_component():
    r = result(clips=[clip("a.wav", 0, 10, 0, 10), clip("b.wav", 5, 10, 8, 20),
                      clip("c.wav", 12, 10, 18, 30)])
    flags = likely_best_take(r, {"a.wav": 0.1, "b.wav": 0.2, "c.wav": 0.9})
    assert flags == {"a.wav": False, "b.wav": False, "c.wav": True}


def test_empty_input_gives_valid_report():
    text = format_report(result(), [])
    assert text.strip()
    for header in ("UNKNOWN RECORDINGS", "IGNORED STRAY SEGMENTS", "BREAKS",
                   "WARNINGS", "LIKELY BEST TAKES", "MOVED SINCE"):
        assert header not in text
    assert "placed clips: 0" in text
    assert likely_best_take(result(), {}) == {}


def test_sections_in_order_and_best_take_sentence():
    entry = UnknownEntry("u.wav", "why", ())
    r = result(
        clips=[clip("a.wav", 0, 10, 0, 10)],
        breaks=[TimelineBreak(1.0, 1, 2)], warnings=["w"], entries=[entry],
    )
    text = format_report(r, [evid("a.wav", (1,))], {"a.wav": 5.0},
                         {"a.wav": True})
    heads = ["UNKNOWN RECORDINGS", "IGNORED STRAY SEGMENTS", "BREAKS",
             "WARNINGS", "LIKELY BEST TAKES", "MOVED SINCE PREVIOUS RUN"]
    positions = [text.index(h) for h in heads]
    assert positions == sorted(positions)
    assert "informational" in text and "moves no clip" in text
    assert "LIKELY BEST TAKES" not in format_report(r, [])


def test_deterministic_under_shuffled_input():
    clips = [clip(f"{n}.wav", i * 3.0) for i, n in enumerate("abcdef")]
    evs = [evid(f"{n}.wav", (i,)) for i, n in enumerate("abcdef")]
    prev = {f"{n}.wav": 0.0 for n in "abcdefg"}
    best = {f"{n}.wav": n in "bd" for n in "abcdef"}
    base = format_report(result(clips=clips), evs, prev, best)
    rng = random.Random(1)
    for _ in range(5):
        c, e = clips[:], evs[:]
        rng.shuffle(c)
        rng.shuffle(e)
        items = list(prev.items())
        rng.shuffle(items)
        bitems = list(best.items())
        rng.shuffle(bitems)
        assert format_report(result(clips=c), e, dict(items),
                             dict(bitems)) == base


def test_tie_goes_to_smallest_name_regardless_of_clip_order():
    r = result(clips=[clip("z.wav", 0, 10, 0, 10), clip("m.wav", 1, 10, 0, 10),
                      clip("b.wav", 2, 10, 0, 10)])
    flags = likely_best_take(r, {"z.wav": 0.5, "m.wav": 0.5, "b.wav": 0.5})
    assert flags == {"z.wav": False, "m.wav": False, "b.wav": True}


# ------------------------------------------------------------ final review


def test_no_anchor_unknown_prints_the_rejected_evidence_span():
    entry = UnknownEntry("u.wav", "no usable anchors (no shared-word evidence)", (),
                         evidence_span=(2532, 2533))
    text = format_report(result(entries=[entry]), [])
    assert ("evidence pointed at words 2532-2533; none of its matched words "
            "lie there") in text


def test_other_unknown_with_span_prints_neutral_span_and_single_word():
    entry = UnknownEntry("u.wav", "file duration is not positive", (),
                         evidence_span=(40, 40))
    text = format_report(result(entries=[entry]), [])
    assert "evidence span: word 40" in text
    assert "pointed at" not in text


def test_unknown_without_span_prints_no_span_line():
    entry = UnknownEntry("u.wav", "evidence status is 'unknown'", ())
    text = format_report(result(entries=[entry]), [])
    assert "span" not in text and "pointed at" not in text


def test_single_word_ranges_say_word():
    entry = UnknownEntry("u.wav", "tied", (CandidateSpan(7, 7, 0.5),))
    r = result(breaks=[TimelineBreak(1.0, 1356, 1356)], entries=[entry])
    text = format_report(r, [])
    assert "word 1356 not recorded" in text and "words 1356-1356" not in text
    assert "word 7 (score 0.500)" in text and "words 7-7" not in text


def test_report_prints_bare_names_everywhere():
    full_a, full_b = "RECORDINGS\\New Recording 1.m4a", "RECORDINGS\\New Recording 2.m4a"
    full_u = "RECORDINGS\\New Recording 9.m4a"
    r = result(
        clips=[clip(full_a, 0, 10, 0, 10), clip(full_b, 2, 10, 0, 10)],
        unknown_clips=[clip(full_u, 30.0)],
        warnings=[f"{full_b}: moved 1.000 s later to avoid speech of {full_a} (join)"],
        entries=[UnknownEntry(full_u, "why", ())],
    )
    ev = RecordingEvidence(full_a, "placed", 0, 10, (), (4,), (), "")
    text = format_report(r, [ev], previous_starts={full_a: 3.0},
                         best_takes={full_a: True, full_b: False})
    assert "RECORDINGS\\" not in text
    assert ("New Recording 2.m4a: moved 1.000 s later to avoid speech of "
            "New Recording 1.m4a (join)") in text
    assert "  New Recording 9.m4a: why" in text
    assert "  New Recording 1.m4a: segments 4" in text
    assert "New Recording 1.m4a: moved from 3.000 to 0.000" in text


def test_best_takes_list_every_member_of_each_stacked_group():
    clips = [
        clip("a.wav", 0, 10, 0, 10), clip("b.wav", 2, 10, 5, 15),
        clip("solo.wav", 100, 10, 50, 60),
        clip("c.wav", 200, 10, 70, 80), clip("d.wav", 201, 10, 70, 80),
        clip("e.wav", 202, 10, 70, 80),
    ]
    r = result(clips=clips)
    flags = likely_best_take(r, {"a.wav": 0.4, "b.wav": 0.8, "c.wav": 0.3,
                                 "d.wav": 0.9, "e.wav": 0.1})
    text = format_report(r, [], best_takes=flags)
    section = text[text.index("LIKELY BEST TAKES"):]
    assert "  a.wav, b.wav*" in section
    assert "  c.wav, d.wav*, e.wav" in section
    assert "solo.wav" not in section
    assert "* = likely best take" in section
    assert "informational" in section and "moves no clip" in section
