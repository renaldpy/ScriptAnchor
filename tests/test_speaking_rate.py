"""
Tests for engine/speaking_rate.py: the one global conversion from
master-script word index to seconds, measured from the recordings'
own word-level anchors.
"""

import pytest

from engine.speaking_rate import (
    MIN_RATE_ANCHORS,
    MIN_RATE_SPAN_SECONDS,
    measure_recording_rate,
    measure_speaking_rate,
)


def _samples(words_per_second: float, seconds: int = 30, offset: float = 0.0):
    """Anchors where master word index advances at a steady rate."""
    return [
        (int(round(words_per_second * t)), offset + float(t))
        for t in range(seconds + 1)
    ]


def test_recording_rate_is_slope_of_word_index_against_time():
    # Arrange
    samples = _samples(words_per_second=2.5)

    # Act
    rate = measure_recording_rate(samples)

    # Assert
    assert rate == pytest.approx(2.5, rel=1e-3)


def test_recording_rate_is_none_with_too_few_anchors():
    # Arrange
    samples = _samples(words_per_second=2.5, seconds=MIN_RATE_ANCHORS - 2)

    # Act
    rate = measure_recording_rate(samples)

    # Assert
    assert rate is None


def test_recording_rate_is_none_when_time_span_is_too_short():
    # Arrange: plenty of anchors, but all within a fraction of a second
    samples = [(i, i * 0.01) for i in range(MIN_RATE_ANCHORS * 2)]
    assert (samples[-1][1] - samples[0][1]) < MIN_RATE_SPAN_SECONDS

    # Act
    rate = measure_recording_rate(samples)

    # Assert
    assert rate is None


def test_recording_rate_is_none_when_word_index_does_not_advance():
    # Arrange: time moves forward but the matched word index goes backwards
    samples = [(100 - t, float(t)) for t in range(30)]

    # Act
    rate = measure_recording_rate(samples)

    # Assert
    assert rate is None


def test_global_rate_is_median_of_qualifying_recordings():
    # Arrange: three honest recordings at 2.0, 2.4, 3.0 words/s and one
    # wildly off recording whose median must not be dragged by
    samples_by_recording = {
        "a.m4a": _samples(2.0),
        "b.m4a": _samples(2.4),
        "c.m4a": _samples(3.0),
        "outlier.m4a": _samples(40.0),
    }

    # Act
    speaking_rate = measure_speaking_rate(samples_by_recording)

    # Assert
    assert speaking_rate is not None
    assert speaking_rate.words_per_second == pytest.approx(2.7, rel=1e-2)
    assert {r.recording_file for r in speaking_rate.per_recording} == set(
        samples_by_recording
    )


def test_recordings_without_a_rate_are_listed_as_skipped():
    # Arrange
    samples_by_recording = {
        "good.m4a": _samples(2.0),
        "too_short.m4a": _samples(2.0, seconds=2),
    }

    # Act
    speaking_rate = measure_speaking_rate(samples_by_recording)

    # Assert
    assert speaking_rate.skipped == ("too_short.m4a",)


def test_global_rate_is_none_when_no_recording_qualifies():
    # Arrange
    samples_by_recording = {"tiny.m4a": _samples(2.0, seconds=2)}

    # Act
    speaking_rate = measure_speaking_rate(samples_by_recording)

    # Assert
    assert speaking_rate is None
