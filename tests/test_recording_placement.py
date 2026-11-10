"""
Tests for engine/recording_placement.py: a recording's timeline start
comes from its OPENING anchors, so that its first spoken words land at
the same timeline time as the same master-script words in every take.
"""

import pytest

from engine.recording_placement import (
    OPENING_ANCHOR_COUNT,
    Anchor,
    estimate_placement,
    word_drift_seconds,
)


SECONDS_PER_WORD = 0.5  # i.e. 2 words per second


def _consistent_anchors(start_offset: float, count: int = 12) -> list[Anchor]:
    """Anchors that all imply the recording starts at `start_offset`."""
    anchors = []
    for word in range(count):
        master_time = word * SECONDS_PER_WORD
        recording_time = master_time - start_offset
        anchors.append(Anchor(word, recording_time, weight=1.0))
    return anchors


def test_offset_is_recovered_from_consistent_anchors():
    # Arrange
    anchors = _consistent_anchors(start_offset=3.0)

    # Act
    estimate = estimate_placement(anchors, SECONDS_PER_WORD)

    # Assert
    assert estimate.offset == pytest.approx(3.0)
    assert estimate.reliable is True
    assert estimate.anchor_count == len(anchors)


def test_a_single_far_off_anchor_is_rejected_as_an_outlier():
    # Arrange: the far-off anchor is late in the take, so it is not an
    # opening anchor, and it is rejected from the reliability count
    anchors = _consistent_anchors(start_offset=3.0)
    anchors.append(Anchor(50, 2.0, weight=1.0))  # implies a start near 23s

    # Act
    estimate = estimate_placement(anchors, SECONDS_PER_WORD)

    # Assert
    assert estimate.offset == pytest.approx(3.0)
    assert estimate.anchor_count == len(anchors) - 1


def test_offset_comes_from_the_opening_words_not_the_rest_of_the_take():
    # Arrange: the first three words agree on a start of 1.0s; later words
    # imply a start of 9.0s
    opening = [Anchor(word, word * SECONDS_PER_WORD - 1.0, 1.0) for word in range(3)]
    later = [Anchor(word, word * SECONDS_PER_WORD - 9.0, 1.0) for word in range(3, 20)]

    # Act
    estimate = estimate_placement(opening + later, SECONDS_PER_WORD)

    # Assert
    assert estimate.offset == pytest.approx(1.0)


def test_one_misheard_opening_word_does_not_move_the_start():
    # Arrange: the opening words imply 1.0, 1.2 and 5.0; the median is 1.2
    anchors = [
        Anchor(0, 0.0 - 1.0, 1.0),
        Anchor(1, 0.5 - 1.2, 1.0),
        Anchor(2, 1.0 - 5.0, 1.0),
    ]

    # Act
    estimate = estimate_placement(anchors, SECONDS_PER_WORD)

    # Assert
    assert estimate.offset == pytest.approx(1.2)


def test_first_spoken_word_lands_at_its_script_time():
    # Arrange: a take whose first matched word (master word 32) is spoken
    # 1.25s into the file
    start_of_file_on_timeline = 13.8
    anchors = [
        Anchor(
            word,
            word * SECONDS_PER_WORD - start_of_file_on_timeline,
            1.0,
        )
        for word in range(32, 42)
    ]

    # Act
    estimate = estimate_placement(anchors, SECONDS_PER_WORD)

    # Assert: the opening word's timeline time equals its script time
    first = anchors[0]
    assert estimate.offset + first.recording_time == pytest.approx(
        first.master_word * SECONDS_PER_WORD
    )


def test_no_anchors_means_no_estimate():
    # Act / Assert
    assert estimate_placement([], SECONDS_PER_WORD) is None


def test_negative_offsets_are_kept_for_the_planner_to_shift():
    # Arrange: the recording begins before the script's first word
    anchors = _consistent_anchors(start_offset=-4.0)

    # Act
    estimate = estimate_placement(anchors, SECONDS_PER_WORD)

    # Assert
    assert estimate.offset == pytest.approx(-4.0)


def test_opening_anchor_count_is_three():
    # The rule was chosen from measurements; changing it changes alignment.
    assert OPENING_ANCHOR_COUNT == 3


def test_word_drift_is_zero_when_every_word_agrees_with_the_offset():
    # Arrange
    anchors = _consistent_anchors(start_offset=3.0)

    # Act / Assert
    assert word_drift_seconds(anchors, SECONDS_PER_WORD, 3.0) == pytest.approx(0.0)


def test_word_drift_is_the_median_distance_of_words_from_the_offset():
    # Arrange: five words sit 0, 0, 0, 1, 2 seconds away from the offset
    anchors = [Anchor(w, w * SECONDS_PER_WORD - 3.0, 1.0) for w in range(5)]
    anchors[3] = Anchor(3, anchors[3].recording_time - 1.0, 1.0)
    anchors[4] = Anchor(4, anchors[4].recording_time - 2.0, 1.0)

    # Act / Assert
    assert word_drift_seconds(anchors, SECONDS_PER_WORD, 3.0) == pytest.approx(0.0)
