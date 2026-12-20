import pytest

from utils.conflict_decisions_file import (
    ConflictAssignment,
    save_conflict_decision,
    load_conflict_decisions,
    validate_assignments,
)


def test_validate_assignments_accepts_a_full_tiling():
    validate_assignments(
        [ConflictAssignment(12, 13, "RECORDINGS/A.m4a"),
         ConflictAssignment(14, 15, "RECORDINGS/B.m4a")],
        first_word=12, last_word=15,
    )  # no raise


def test_validate_assignments_rejects_a_gap():
    with pytest.raises(ValueError):
        validate_assignments(
            [ConflictAssignment(12, 13, "RECORDINGS/A.m4a")],
            first_word=12, last_word=15,
        )


def test_save_then_load_roundtrips_and_keeps_entries_at_different_positions_distinct(tmp_path):
    path = tmp_path / "conflict_decisions.json"
    save_conflict_decision(path, "12:[...]", 12, 15,
                            [ConflictAssignment(12, 15, "RECORDINGS/A.m4a")])
    save_conflict_decision(path, "400:[...]", 400, 401,
                            [ConflictAssignment(400, 401, "RECORDINGS/B.m4a")])
    decisions = load_conflict_decisions(path)
    assert set(decisions) == {"12:[...]", "400:[...]"}
    assert decisions["12:[...]"].assignments[0].recording_file == "RECORDINGS/A.m4a"
