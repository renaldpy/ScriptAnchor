"""
/conflicts routes (web/app.py): tested at the same pure-function level as
the rest of this module's routes (see tests/test_review_correction.py) --
there is no FastAPI TestClient fixture anywhere in this codebase, and
web/app.py's module-level pipeline-job state (globals loaded from pickles
on disk) is not designed to be exercised through one; see the ledger's
Task 5 ruling.
"""

from engine.conflict_groups import ConflictGroup
from utils.conflict_decisions_file import ConflictAssignment, ConflictDecision
from utils.models import SegmentAlignment
from web.app import _conflict_group_listing, _default_assignments, _resolve_assignments


def _alignment(recording_file, master_start, master_end, confidence, verified=True):
    return SegmentAlignment(
        segment_id=1, recording_file=recording_file,
        master_start=master_start, master_end=master_end, confidence=confidence,
        candidate_count=1, verified=verified, best_candidate=0,
        word_count=master_end - master_start + 1,
    )


def test_default_assignments_picks_the_single_highest_confidence_recording():
    alignments = [
        _alignment("RECORDINGS/A.m4a", 10, 13, 0.9),
        _alignment("RECORDINGS/B.m4a", 10, 13, 0.4),
    ]
    group = ConflictGroup("10:[...]", 10, 13, ("RECORDINGS/A.m4a", "RECORDINGS/B.m4a"))
    assert _default_assignments(group, alignments) == [
        ConflictAssignment(10, 13, "RECORDINGS/A.m4a"),
    ]


def test_default_assignments_ignores_an_unverified_alignment_even_if_it_has_higher_confidence():
    alignments = [
        _alignment("RECORDINGS/A.m4a", 10, 13, 0.99, verified=False),
        _alignment("RECORDINGS/B.m4a", 10, 13, 0.4),
    ]
    group = ConflictGroup("10:[...]", 10, 13, ("RECORDINGS/A.m4a", "RECORDINGS/B.m4a"))
    assert _default_assignments(group, alignments) == [
        ConflictAssignment(10, 13, "RECORDINGS/B.m4a"),
    ]


def test_default_assignments_splits_at_a_confidence_handoff():
    alignments = [
        _alignment("A", 10, 11, 0.9),
        _alignment("B", 10, 13, 0.5),
    ]
    group = ConflictGroup("10:[...]", 10, 13, ("A", "B"))
    assert _default_assignments(group, alignments) == [
        ConflictAssignment(10, 11, "A"),
        ConflictAssignment(12, 13, "B"),
    ]


def test_resolve_assignments_uses_the_saved_decision_when_it_still_fits():
    group = ConflictGroup("10:[...]", 10, 13, ("A", "B"))
    decision = ConflictDecision((ConflictAssignment(10, 13, "A"),))
    assert _resolve_assignments(group, decision, []) == [ConflictAssignment(10, 13, "A")]


def test_resolve_assignments_falls_back_to_the_default_when_the_decision_is_stale():
    # The group grew (now 10-15) since this decision (covering only 10-13) was saved.
    group = ConflictGroup("10:[...]", 10, 15, ("A", "B"))
    stale_decision = ConflictDecision((ConflictAssignment(10, 13, "A"),))
    alignments = [
        _alignment("A", 10, 15, 0.9),
        _alignment("B", 10, 15, 0.4),
    ]
    assert _resolve_assignments(group, stale_decision, alignments) == [
        ConflictAssignment(10, 15, "A"),
    ]


def test_conflict_group_listing_marks_resolved_and_sorts_by_span_length():
    g1 = ConflictGroup("a", 0, 1, ("A", "B"))    # span 2
    g2 = ConflictGroup("b", 5, 10, ("A", "C"))   # span 6
    listing = _conflict_group_listing([g1, g2], {"a": ConflictDecision(())})
    assert [row["id"] for row in listing] == ["b", "a"]
    assert listing[0]["resolved"] is False
    assert listing[1]["resolved"] is True
