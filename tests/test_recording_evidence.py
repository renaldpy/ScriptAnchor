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


def test_equal_word_counts_broken_by_mean_confidence():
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
