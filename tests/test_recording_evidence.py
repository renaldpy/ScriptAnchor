"""Tests for engine.recording_evidence (regions, D20). Self-contained fixtures."""
from engine.recording_evidence import (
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
