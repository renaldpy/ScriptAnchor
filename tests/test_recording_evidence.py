"""Tests for engine.recording_evidence (regions, D20). Self-contained fixtures."""
from utils.models import Decision
from engine.recording_evidence import (
    CandidateSpan,
    DEFAULT_MIN_DOMINANCE,
    DEFAULT_SHORT_FRAGMENT_WORDS,
    EvidenceSettings,
    SegmentEvidence,
    build_evidence,
)


def seg(segment_id: int, first: int, last: int, confidence: float = 1.0) -> SegmentEvidence:
    return SegmentEvidence(
        segment_id=segment_id,
        matched_words=tuple(range(first, last + 1)),
        confidence=confidence,
        candidates=(),
    )


def test_defaults_are_named_constants():
    settings = EvidenceSettings()
    assert settings.min_dominance == DEFAULT_MIN_DOMINANCE
    assert settings.short_fragment_words == DEFAULT_SHORT_FRAGMENT_WORDS == 4


def test_stray_segment_ignored_main_region_decides():
    main = [seg(i, 2871 + 9 * k, 2879 + 9 * k) for k, i in enumerate([1, 2, 3])]
    stray = seg(4, 2005, 2006, 0.285)
    rest = [seg(i, 2898 + 8 * k, 2905 + 8 * k) for k, i in enumerate([5, 6, 7, 8])]
    rest[-1] = seg(8, 2922, 2929)
    result = build_evidence("r.m4a", main + [stray] + rest, [], EvidenceSettings())
    assert result.status == "placed"
    assert result.first_word == 2871
    assert result.last_word == 2929
    assert result.ignored_segments == (4,)
    assert 2005 not in result.anchored_words
    assert list(result.anchored_words) == sorted(result.anchored_words)


def test_in_order_segments_form_one_region_and_ignore_nothing():
    segs = [seg(1, 10, 14), seg(2, 15, 20), seg(3, 30, 33)]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (10, 33)
    assert result.ignored_segments == ()


def test_no_dominant_region_is_unknown():
    segs = [seg(1, 100, 109), seg(2, 10, 19)]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "unknown"
    assert result.first_word is None and result.last_word is None
    assert result.anchored_words == ()
    assert result.reason


def test_larger_region_wins_on_matched_words_even_with_lower_confidence():
    segs = [seg(1, 100, 104, 1.0), seg(2, 10, 29, 0.6)]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings(min_dominance=0.5))
    assert result.status == "placed"
    assert result.first_word == 10
    assert result.ignored_segments == (1,)


def test_equal_word_counts_equal_segments_broken_by_confidence():
    segs = [seg(1, 100, 109, 0.4), seg(2, 10, 19, 0.9)]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings(min_dominance=0.5))
    assert result.status == "placed"
    assert result.first_word == 10
    assert result.ignored_segments == (1,)


def test_recording_without_matches_is_unknown():
    empty = SegmentEvidence(segment_id=1, matched_words=(), confidence=0.0, candidates=())
    for segments in ([], [empty]):
        result = build_evidence("r.m4a", segments, [], EvidenceSettings())
        assert result.status == "unknown"
        assert result.anchored_words == ()
        assert result.reason


def test_equal_word_counts_broken_by_word_weighted_confidence():
    # One 10-word segment at 0.9 beats three segments (10 words) at 0.5, even
    # though the three segments have the larger total confidence (1.5 > 0.9).
    one = seg(1, 200, 209, 0.9)
    three = [seg(2, 10, 13, 0.5), seg(3, 14, 16, 0.5), seg(4, 17, 19, 0.5)]
    result = build_evidence("r.m4a", [one, *three], [], EvidenceSettings(min_dominance=0.5))
    assert result.status == "placed"
    assert result.first_word == 200
    assert result.ignored_segments == (2, 3, 4)


def test_unsorted_matched_words_are_ordered_by_min_and_max():
    # (14..10) reversed then 12..16: by min/max the second starts inside the
    # first, so they are two equal regions (unknown), not one chain.
    first = SegmentEvidence(1, (14, 13, 12, 11, 10), 1.0, ())
    second = SegmentEvidence(2, (12, 13, 14, 15, 16), 1.0, ())
    result = build_evidence("r.m4a", [first, second], [], EvidenceSettings(min_dominance=0.9))
    assert result.status == "unknown"


def test_script_increasing_early_stray_is_part_of_the_region():
    # Accepted D20 behaviour: a stray that increases in script order relative
    # to the main region is absorbed into it (first_word widens).
    segs = [seg(1, 5, 6, 0.3), seg(2, 100, 119)]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "placed"
    assert result.first_word == 5
    assert result.ignored_segments == ()


def test_shared_boundary_word_is_counted_once():
    segs = [seg(1, 10, 14), seg(2, 14, 20)]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings(min_dominance=1.0))
    assert result.status == "placed"
    assert result.anchored_words == tuple(range(10, 21))


def test_tie_break_separates_word_weighted_from_plain_mean_and_total():
    # Both regions hold 10 words and cannot chain (B is higher in the script
    # but earlier in audio order).  Word-weighted: A = 9*0.4 + 1*1.0 = 4.6,
    # B = 10*0.5 = 5.0, so B wins.  A plain mean of segment confidences
    # (A 0.7 vs B 0.5) or a plain total (A 1.4 vs B 0.5) would pick A.
    region_b = seg(1, 100, 109, 0.5)
    region_a = [seg(2, 20, 28, 0.4), seg(3, 29, 29, 1.0)]
    result = build_evidence(
        "r.m4a", [region_b, *region_a], [], EvidenceSettings(min_dominance=0.5)
    )
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (100, 109)
    assert result.ignored_segments == (2, 3)


# --- Fragments and ties (D17-D19) ---------------------------------------

def cand(first: int, last: int, score: float) -> CandidateSpan:
    return CandidateSpan(first, last, score)


def frag(segment_id: int, words: tuple[int, ...], candidates, confidence: float = 1.0):
    return SegmentEvidence(segment_id, words, confidence, tuple(candidates))


def test_fragment_prefers_whole_sentence_candidate():
    candidates = [cand(10, 14, 0.65), cand(300, 301, 0.65), cand(900, 903, 0.65), cand(40, 41, 0.65)]
    segs = [frag(1, (300, 301), candidates)]
    result = build_evidence("r.m4a", segs, [(300, 301), (500, 520)], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (300, 301)
    assert result.anchored_words == (300, 301)
    assert result.candidates == ()
    assert result.ignored_segments == ()
    assert "whole sentence" in result.reason


def test_tied_fragment_without_whole_sentence_is_unknown_with_candidates():
    candidates = [cand(50, 52, 0.7), cand(20, 22, 0.7), cand(80, 82, 0.4)]
    segs = [frag(1, (21, 51, 52), candidates)]
    result = build_evidence("r.m4a", segs, [(1, 5)], EvidenceSettings())
    assert result.status == "unknown"
    assert result.first_word is None and result.last_word is None
    assert result.candidates == (cand(20, 22, 0.7), cand(50, 52, 0.7))
    assert "tied" in result.reason


def test_fragment_with_single_best_candidate_is_placed():
    candidates = [cand(20, 24, 0.5), cand(60, 64, 0.9)]
    segs = [frag(1, (61, 62), candidates)]
    result = build_evidence("r.m4a", segs, [(1, 5)], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (60, 64)
    assert result.anchored_words == (61, 62)
    assert result.candidates == ()


def test_full_sentence_recording_not_treated_as_fragment():
    # 17 matched words: region logic decides, the tied candidates are ignored.
    segs = [SegmentEvidence(1, tuple(range(100, 117)), 1.0,
                            (cand(100, 116, 0.5), cand(400, 416, 0.5)))]
    result = build_evidence("r.m4a", segs, [(400, 416)], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (100, 116)
    assert "dominant region" in result.reason


def test_tied_whole_sentence_candidates_are_unknown_listing_only_those():
    candidates = [cand(30, 31, 0.8), cand(10, 11, 0.8), cand(70, 73, 0.8)]
    segs = [frag(1, (10, 11), candidates)]
    result = build_evidence("r.m4a", segs, [(10, 11), (30, 31)], EvidenceSettings())
    assert result.status == "unknown"
    assert result.candidates == (cand(10, 11, 0.8), cand(30, 31, 0.8))


def test_whole_sentence_with_lower_score_still_beats_better_partial():
    candidates = [cand(30, 31, 0.5), cand(70, 73, 0.9)]
    segs = [frag(1, (30, 31), candidates)]
    result = build_evidence("r.m4a", segs, [(30, 31)], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (30, 31)


def test_duplicate_candidate_spans_across_segments_are_deduped_keeping_best():
    segs = [
        frag(1, (20, 21), [cand(20, 22, 0.6), cand(60, 62, 0.8)]),
        frag(2, (20,), [cand(20, 22, 0.9)]),
    ]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (20, 22)
    assert result.anchored_words == (20, 21)


def test_duplicate_spans_do_not_create_a_false_tie():
    segs = [
        frag(1, (20, 21), [cand(20, 22, 0.8)]),
        frag(2, (20,), [cand(20, 22, 0.8)]),
    ]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "placed"


def test_float_noise_does_not_split_a_tie():
    segs = [frag(1, (20, 50), [cand(20, 22, 0.65), cand(50, 52, 0.65 + 1e-12)])]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "unknown"
    assert len(result.candidates) == 2


def test_fragment_without_candidates_falls_back_to_region_logic():
    segs = [seg(1, 10, 11)]
    result = build_evidence("r.m4a", segs, [(10, 11)], EvidenceSettings())
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (10, 11)
    assert "dominant region" in result.reason


def test_placed_fragment_may_have_no_anchored_words():
    segs = [frag(1, (20,), [cand(60, 62, 0.9)])]
    result = build_evidence("r.m4a", segs, [], EvidenceSettings())
    assert result.status == "placed"
    assert result.anchored_words == ()


# --- Decisions-file override (D25) ----------------------------------------

def test_override_position_places_recording():
    segs = [seg(1, 10, 19)]
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("position", 12, 15)
    )
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (12, 15)
    assert result.anchored_words == (12, 13, 14, 15)
    assert result.ignored_segments == ()
    assert result.candidates == ()
    assert result.reason == "decision file: position chosen by a person"


def test_override_unknown_forces_unknown():
    segs = [seg(1, 10, 19)]
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("unknown")
    )
    assert result.status == "unknown"
    assert result.first_word is None and result.last_word is None
    assert result.anchored_words == () and result.ignored_segments == ()
    assert result.reason == "decision file: marked unknown"


def test_override_beats_a_tied_fragment():
    candidates = [cand(20, 22, 0.7), cand(50, 52, 0.7)]
    segs = [frag(1, (21, 51), candidates)]
    assert build_evidence("r.m4a", segs, [], EvidenceSettings()).status == "unknown"
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("position", 50, 52)
    )
    assert result.status == "placed"
    assert (result.first_word, result.last_word) == (50, 52)
    assert result.anchored_words == (51,)
    assert result.candidates == ()


def test_override_beats_the_region_logic():
    segs = [seg(1, 100, 109), seg(2, 10, 19)]
    assert build_evidence("r.m4a", segs, [], EvidenceSettings()).status == "unknown"
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("position", 10, 19)
    )
    assert result.status == "placed"
    assert result.anchored_words == tuple(range(10, 20))
    placed = [seg(1, 10, 19)]
    moved = build_evidence(
        "r.m4a", placed, [], EvidenceSettings(), Decision("position", 500, 505)
    )
    assert (moved.first_word, moved.last_word) == (500, 505)
    assert moved.anchored_words == ()


def test_override_position_anchors_only_matched_words_inside_span():
    segs = [seg(1, 10, 12), seg(2, 40, 42)]
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("position", 11, 40)
    )
    assert result.anchored_words == (11, 12, 40)


def test_override_unknown_keeps_automatic_candidates():
    candidates = [cand(20, 22, 0.7), cand(50, 52, 0.7)]
    segs = [frag(1, (21, 51), candidates)]
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("unknown")
    )
    assert result.status == "unknown"
    assert result.candidates == (cand(20, 22, 0.7), cand(50, 52, 0.7))


def test_override_none_leaves_behaviour_unchanged():
    segs = [seg(1, 10, 19)]
    assert build_evidence("r.m4a", segs, [], EvidenceSettings(), None) == build_evidence(
        "r.m4a", segs, [], EvidenceSettings()
    )


# --- from_decision marks a person's position (final review item 1) ---------


def test_from_decision_true_for_position_override():
    segs = [seg(1, 10, 20)]
    result = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("position", 500, 505)
    )
    assert result.from_decision is True
    assert result.anchored_words == ()


def test_from_decision_false_without_override_and_for_unknown_override():
    segs = [seg(1, 10, 20)]
    automatic = build_evidence("r.m4a", segs, [], EvidenceSettings())
    marked = build_evidence(
        "r.m4a", segs, [], EvidenceSettings(), Decision("unknown")
    )
    assert automatic.from_decision is False
    assert marked.from_decision is False
