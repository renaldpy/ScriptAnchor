from engine.boundry_refinment import refine_boundary
from utils.models import Alignment, TracebackStep


DATABASE = object()  # truthy, as in production (the old code gated on it)


def _step(master_index, word, operation="MATCH"):
    return TracebackStep(
        segment_index=master_index,
        master_index=master_index,
        segment_word=word,
        master_word=word,
        operation=operation,
    )


def _alignment(traceback, anchor=1129):
    return Alignment(
        segment_id=47,
        candidate=None,
        similarity=1.0,
        anchors=[],
        traceback=traceback,
        statistics=None,
        master_anchor=anchor,
        segment_anchor=0,
        verified_words=len(traceback),
    )


def test_digit_in_segment_does_not_pin_boundaries():
    steps = [
        _step(i, "6" if i == 1129 else f"word{i}") for i in range(1124, 1141)
    ]

    assert refine_boundary(_alignment(steps), None, DATABASE) == (1124, 1140)


def test_no_digit_returns_first_and_last_match():
    steps = [_step(i, f"word{i}") for i in range(10, 16)]
    steps.insert(0, _step(None, "x", operation="INSERT"))

    assert refine_boundary(_alignment(steps, anchor=12), None, DATABASE) == (10, 15)


def test_no_matches_returns_anchor_twice():
    steps = [_step(5, "a", operation="SUBSTITUTE")]

    assert refine_boundary(_alignment(steps, anchor=7), None, DATABASE) == (7, 7)
    assert refine_boundary(_alignment([], anchor=9), None, DATABASE) == (9, 9)
