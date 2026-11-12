"""Unit tests for utils/chain_assembly.py (pure helpers of run_chain_timeline)."""

import json
import math
from types import SimpleNamespace

import pytest

from engine.audio_clip_planner import make_clip
from engine.chain_timeline import ChainResult, UnknownEntry
from engine.recording_evidence import CandidateSpan, RecordingEvidence, SegmentEvidence
from engine.recording_placement import Anchor
from utils.chain_assembly import (
    assign_chain_tracks,
    bare_name,
    bare_to_full_map,
    build_all_evidence,
    build_chain_inputs,
    build_notes,
    build_segment_evidence,
    candidate_span,
    chain_starts,
    check_decision_ranges,
    fallback_failure_message,
    possible_fallback_durations,
    clip_metadata,
    confidence_by_recording,
    matched_master_words,
    natural_name_key,
    order_ranks,
    parse_previous_run,
    speech_interval,
    to_full_keys,
    with_durations,
)
from utils.models import (
    KIND_POSITION,
    KIND_UNKNOWN,
    Candidate,
    Decision,
    Evidence,
    Recording,
    RecordingSegment,
    RecordingWord,
    SegmentAlignment,
    TracebackStep,
)

A = "RECORDINGS\\New Recording 1.m4a"
B = "RECORDINGS\\New Recording 2.m4a"


def step(op, master, seg=0):
    return TracebackStep(seg, master, "w", "w", op)


def alignment(*steps):
    return SimpleNamespace(traceback=list(steps))


def ev_item(offset, position, size):
    return Evidence(offset, position, (), "", size, 1.0)


def cand(start, score, evidence=()):
    return Candidate(start, score, len(evidence), list(evidence))


def seg_alignment(segment_id, confidence, word_count, candidates=()):
    return SegmentAlignment(
        segment_id, A, 0, 0, confidence, len(candidates), True, 0, word_count,
        list(candidates),
    )


def word(start, end):
    return RecordingWord("w", start, end, None, None)


def segment(seg_id, words):
    return RecordingSegment(seg_id, A, 0.0, 1.0, "", list(words), None)


def evidence(name, status="placed", first=0, last=5, ignored=(), candidates=()):
    return RecordingEvidence(
        name, status, first, last, (), tuple(ignored), tuple(candidates), "r"
    )


# ---------------------------------------------------------------- names


def test_bare_name_strips_windows_and_posix_dirs():
    assert bare_name("RECORDINGS\\New Recording 211(1).m4a") == "New Recording 211(1).m4a"
    assert bare_name("RECORDINGS/x.m4a") == "x.m4a"
    assert bare_name("x.m4a") == "x.m4a"


def test_bare_to_full_map_and_duplicate_rejected():
    assert bare_to_full_map([A, B]) == {
        "New Recording 1.m4a": A, "New Recording 2.m4a": B,
    }
    with pytest.raises(ValueError, match="New Recording 1.m4a"):
        bare_to_full_map([A, "other/New Recording 1.m4a"])


def test_to_full_keys_translates_known_and_keeps_unknown():
    table = bare_to_full_map([A])
    assert to_full_keys({"New Recording 1.m4a": 1.0, "gone.m4a": 2.0}, table) == {
        A: 1.0, "gone.m4a": 2.0,
    }


def test_natural_name_key_orders_numbers_and_copies():
    names = [
        "New Recording 212.m4a", "New Recording 211(1).m4a",
        "New Recording 1000.m4a", "New Recording 211.m4a",
        "New Recording 99.m4a", "New Recording 211(10).m4a",
        "New Recording 211(2).m4a",
    ]
    assert sorted(names, key=natural_name_key) == [
        "New Recording 99.m4a", "New Recording 211.m4a",
        "New Recording 211(1).m4a", "New Recording 211(2).m4a",
        "New Recording 211(10).m4a", "New Recording 212.m4a",
        "New Recording 1000.m4a",
    ]


def test_order_ranks_use_creation_time_first():
    late, early = "RECORDINGS\\New Recording 1.m4a", "RECORDINGS\\New Recording 2.m4a"
    ranks = order_ranks([late, early], {late: 200.0, early: 100.0})
    assert ranks == {early: 0, late: 1}


def test_order_ranks_equal_ctimes_fall_back_to_natural_name():
    names = [
        "R\\New Recording 211(1).m4a", "R\\New Recording 212.m4a",
        "R\\New Recording 211.m4a", "R\\New Recording 30.m4a",
    ]
    ranks = order_ranks(names, {n: 5.0 for n in names})
    assert ranks == {
        "R\\New Recording 30.m4a": 0, "R\\New Recording 211.m4a": 1,
        "R\\New Recording 211(1).m4a": 2, "R\\New Recording 212.m4a": 3,
    }


def test_order_ranks_missing_ctime_counts_as_zero():
    ranks = order_ranks([A, B], {A: 1.0})
    assert ranks == {B: 0, A: 1}


# ---------------------------------------------------------------- evidence


def test_matched_master_words_uses_match_steps_only():
    al = alignment(
        step("MATCH", 10), step("SUBSTITUTE", 11), step("MATCH", 12),
        step("INSERT", -1), step("DELETE", 13), step("MATCH", None),
        step("MATCH", -1), step("MATCH", 14),
    )
    assert matched_master_words(al) == (10, 12, 14)


def test_candidate_span_end_from_last_evidence():
    c = cand(100, 6.5, [ev_item(0, 100, 2), ev_item(1, 101, 3)])
    assert candidate_span(c, word_count=9) == CandidateSpan(100, 103, 6.5)


def test_candidate_span_single_unigram():
    c = cand(41, 2.84, [ev_item(0, 41, 1)])
    assert candidate_span(c, word_count=1) == CandidateSpan(41, 41, 2.84)


def test_candidate_span_without_evidence_uses_word_count():
    assert candidate_span(cand(20, 1.0), word_count=4) == CandidateSpan(20, 23, 1.0)


def test_segment_evidence_built_and_missing_alignments_skipped():
    rec = Recording(A, [segment(1, []), segment(2, []), segment(3, [])], 10.0)
    sas = {
        1: seg_alignment(1, 0.9, 2, [cand(5, 3.0, [ev_item(0, 5, 2)])]),
        3: seg_alignment(3, 0.5, 1),
    }
    als = {1: alignment(step("MATCH", 5), step("MATCH", 6))}
    result = build_segment_evidence(rec, sas, als)
    assert result == (
        SegmentEvidence(1, (5, 6), 0.9, (CandidateSpan(5, 6, 3.0),)),
        SegmentEvidence(3, (), 0.5, ()),
    )


def test_build_all_evidence_applies_decision_override():
    segs = {A: (SegmentEvidence(1, (5, 6, 7, 8, 9), 1.0, ()),)}
    auto = build_all_evidence([A], segs, [(5, 9)], {})
    assert auto[A].status == "placed" and auto[A].first_word == 5
    marked = build_all_evidence([A], segs, [(5, 9)], {A: Decision(KIND_UNKNOWN)})
    assert marked[A].status == "unknown"
    moved = build_all_evidence(
        [A], segs, [(5, 9)], {A: Decision(KIND_POSITION, 7, 8)})
    assert (moved[A].first_word, moved[A].last_word) == (7, 8)


# ---------------------------------------------------------------- speech


def test_speech_interval_from_timed_words():
    rec = Recording(A, [
        segment(1, [word(None, None), word(1.5, 2.0)]),
        segment(2, [word(3.0, 4.25), RecordingWord("w", 9.0, None, None, None)]),
    ], 10.0)
    assert speech_interval(rec) == (1.5, 4.25)


def test_speech_interval_no_timed_words():
    rec = Recording(A, [segment(1, [word(None, None)])], 10.0)
    assert speech_interval(rec) == (0.0, 0.0)


# ---------------------------------------------------------------- chain inputs


def test_build_chain_inputs_carries_rank_and_speech():
    rec_a = Recording(A, [segment(1, [word(1.0, 2.0)])], 10.0)
    rec_b = Recording(B, [segment(2, [word(0.5, 3.0)])], 7.0)
    evid = {A: evidence(A), B: evidence(B)}
    anchors = {A: (Anchor(5, 1.0, 1.0),)}
    inputs = build_chain_inputs([rec_a, rec_b], evid, anchors, {A: 1, B: 0})
    by_name = {i.evidence.recording_file: i for i in inputs}
    assert by_name[A].order_key == 1.0 and by_name[B].order_key == 0.0
    assert by_name[A].anchors == (Anchor(5, 1.0, 1.0),)
    assert by_name[B].anchors == ()
    assert (by_name[B].speech_start, by_name[B].speech_end) == (0.5, 3.0)
    assert by_name[B].duration == 7.0
    assert by_name[A].transcript_file.endswith("New Recording 1.txt")


def test_assign_chain_tracks_uses_rank_for_equal_starts():
    clips = (make_clip(A, 0.0, 5.0, "placed"), make_clip(B, 0.0, 5.0, "placed"))
    plan = assign_chain_tracks(clips, (), {A: 1, B: 0})
    assert plan.tracks[0].clips[0].recording_file == B
    assert plan.tracks[1].clips[0].recording_file == A


# ---------------------------------------------------------------- confidence


def test_confidence_by_recording_is_word_weighted_over_region():
    segs = {
        A: (
            SegmentEvidence(1, (1, 2, 3), 1.0, ()),
            SegmentEvidence(2, (4,), 0.2, ()),
            SegmentEvidence(3, (), 0.0, ()),
            SegmentEvidence(4, (90, 91), 0.1, ()),
        ),
        B: (SegmentEvidence(5, (), 0.9, ()),),
    }
    evid = [evidence(A, ignored=(4,)), evidence(B)]
    result = confidence_by_recording(evid, segs)
    assert result.keys() == {A}
    assert result[A] == pytest.approx((3 * 1.0 + 1 * 0.2) / 4)


# ---------------------------------------------------------------- metadata


def chain_result():
    placed = make_clip(A, 0.0, 5.0, "placed", None, 1, 3)
    unknown = make_clip(B, 5.0, 2.0, "unknown")
    entry = UnknownEntry(B, "fragment tied", (CandidateSpan(4, 5, 0.5),))
    return ChainResult((placed,), (unknown,), (), (), (entry,))


def test_clip_metadata_shape_and_json():
    meta = clip_metadata(
        chain_result(), {A: evidence(A, ignored=(7, 9)), B: evidence(B, "unknown")},
        {A: True},
    )
    assert meta == {
        A: {"role": "placed", "likely_best_take": True, "ignored_segments": [7, 9],
            "unknown_reason": None, "tied_candidates": [], "evidence_span": None},
        B: {"role": "unknown", "likely_best_take": False, "ignored_segments": [],
            "unknown_reason": "fragment tied", "tied_candidates": [[4, 5, 0.5]],
            "evidence_span": None},
    }
    json.dumps(meta, allow_nan=False)


def test_chain_starts_bare_names_three_decimals():
    result = chain_result()
    assert chain_starts(result) == {"New Recording 1.m4a": 0.0, "New Recording 2.m4a": 5.0}


# ---------------------------------------------------------------- previous run


def test_parse_previous_run_accepts_numbers():
    assert parse_previous_run({"a.m4a": 1, "b.m4a": 2.5}, "f") == {"a.m4a": 1.0, "b.m4a": 2.5}


@pytest.mark.parametrize("data", [
    [], "x", 3, None,
    {"a.m4a": "1.0"}, {"a.m4a": True}, {"a.m4a": None},
    {"a.m4a": math.nan}, {"a.m4a": math.inf}, {"a.m4a": -math.inf},
])
def test_parse_previous_run_rejects_bad_values(data):
    with pytest.raises(ValueError, match="prev.json"):
        parse_previous_run(data, "prev.json")


# ---------------------------------------------------------------- fix round 1


def test_fallback_duration_flagged_when_equal_to_last_word_end():
    fallback = Recording(A, [segment(1, [word(0.5, 1.0), word(2.0, 7.25)])], 7.25)
    probed = Recording(B, [segment(2, [word(0.5, 7.25)])], 8.9)
    near = Recording("R/c.m4a", [segment(3, [word(0.5, 4.0)])], 4.0005)
    assert possible_fallback_durations([fallback, probed, near]) == (
        "New Recording 1.m4a", "c.m4a")


def test_fallback_duration_without_timed_words_uses_segment_end():
    rec = Recording(A, [RecordingSegment(1, A, 0.0, 3.5, "", [word(None, None)], None)], 3.5)
    assert possible_fallback_durations([rec]) == ("New Recording 1.m4a",)


def test_check_decision_ranges_accepts_in_range_and_unknown():
    check_decision_ranges({
        "a.m4a": Decision(KIND_POSITION, 0, 2929), "b.m4a": Decision(KIND_UNKNOWN),
    }, 2930)


@pytest.mark.parametrize("decision", [
    Decision(KIND_POSITION, 99999, 99999), Decision(KIND_POSITION, 5, 2930),
    Decision(KIND_POSITION, 2930, None),
])
def test_check_decision_ranges_rejects_words_past_the_script(decision):
    with pytest.raises(ValueError, match=r"'a\.m4a'.*0\.\.2929"):
        check_decision_ranges({"a.m4a": decision}, 2930)


def test_build_notes_lists_order_fallback_and_unknown_previous():
    notes = build_notes(("x.m4a", "y.m4a"), ("ghost.m4a",))
    text = "\n".join(notes)
    assert "creation time" in text and "copying RECORDINGS" in text
    assert "possibly fallback duration (ffprobe failed?): 2: x.m4a, y.m4a" in text
    assert "ghost.m4a" in text


def test_build_notes_always_states_fallback_count():
    text = "\n".join(build_notes((), ()))
    assert "possibly fallback duration (ffprobe failed?): 0" in text
    assert "previous-run" not in text


# ---------------------------------------------------------------- fix round 2


def test_with_durations_replaces_only_given_recordings():
    a = Recording(A, [segment(1, [word(0.0, 1.0)])], 1.0)
    b = Recording(B, [], 5.0)
    out = with_durations((a, b), {A: 3.5})
    assert [r.duration for r in out] == [3.5, 5.0]
    assert out[0].segments is a.segments and out[1] is b
    assert a.duration == 1.0  # input not mutated


def test_fallback_failure_message_lists_names():
    text = fallback_failure_message(["x.m4a", "y.m4a"], 134)
    assert "ffprobe failed or is unavailable; clips would be too short (whole-file rule)" in text
    assert "x.m4a, y.m4a" in text and "2 of 134" in text
    assert "--allow-fallback-durations" in text


def test_fallback_failure_message_all_recordings_is_short():
    names = [f"r{i:03d}.m4a" for i in range(134)]
    text = fallback_failure_message(names, 134)
    assert "all 134 recordings" in text and "PATH" in text
    assert "r009.m4a" in text and "r010.m4a" not in text
    assert "and 124 more" in text


def test_build_notes_lists_reprobed_recordings():
    text = " | ".join(build_notes((), (), ("z.m4a",)))
    assert "duration re-probed (ffprobe had failed once): z.m4a" in text
    assert "re-probed" not in " | ".join(build_notes((), ()))


# ---------------------------------------------------------------- final review


def test_clip_metadata_carries_unknown_evidence_span():
    placed = make_clip(A, 0.0, 5.0, "placed", None, 1, 3)
    unknown = make_clip(B, 5.0, 2.0, "unknown")
    entry = UnknownEntry(B, "no usable anchors (no shared-word evidence)", (),
                         evidence_span=(2532, 2533))
    result = ChainResult((placed,), (unknown,), (), (), (entry,))
    meta = clip_metadata(result, {A: evidence(A), B: evidence(B)}, {})
    assert meta[B]["evidence_span"] == [2532, 2533]
    assert meta[A]["evidence_span"] is None
    json.dumps(meta, allow_nan=False)


def test_segment_evidence_skips_unusable_segment_alignments():
    import dataclasses
    rec = Recording(A, [segment(1, []), segment(2, []), segment(3, [])], 10.0)
    good = seg_alignment(1, 0.9, 2, [cand(5, 3.0, [ev_item(0, 5, 2)])])
    unverified = dataclasses.replace(seg_alignment(2, 0.8, 1), verified=False)
    negative = dataclasses.replace(seg_alignment(3, 0.7, 1), master_start=-1)
    als = {1: alignment(step("MATCH", 5), step("MATCH", 6)),
           2: alignment(step("MATCH", 40)), 3: alignment(step("MATCH", 41))}
    result = build_segment_evidence(rec, {1: good, 2: unverified, 3: negative}, als)
    assert [s.segment_id for s in result] == [1]


def test_zero_length_unknown_clips_are_split_off():
    from utils.chain_assembly import split_zero_length
    keep = make_clip(A, 5.0, 2.0, "unknown")
    empty = make_clip(B, 7.0, 0.0, "unknown")
    kept, dropped = split_zero_length((keep, empty))
    assert kept == (keep,)
    assert dropped == ("New Recording 2.m4a",)


def test_build_notes_lists_zero_length_and_name_order():
    text = " | ".join(build_notes((), (), (), zero_length=("z.m4a",), name_order=True))
    assert "zero-length file, not exported: z.m4a" in text
    assert "creation time is unavailable" in text and "name order" in text
    plain = " | ".join(build_notes((), ()))
    assert "zero-length" not in plain and "unavailable" not in plain
