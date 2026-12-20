"""
utils/conflict_decisions_file.py

Plain-JSON store for an editor's saved overlap-compositing decisions,
in the same input-data-only spirit as utils/decisions_file.py. A
conflict group absent from this file has no decision -- "leave as is"
is never writing an entry, not a third stored state.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ConflictAssignment:
    master_first_word: int
    master_last_word: int
    recording_file: str


@dataclass(frozen=True)
class ConflictDecision:
    assignments: tuple[ConflictAssignment, ...]


def validate_assignments(
    assignments: Sequence[ConflictAssignment], first_word: int, last_word: int
) -> None:
    ordered = sorted(assignments, key=lambda a: a.master_first_word)
    if not ordered:
        raise ValueError(f"no assignments to cover [{first_word}, {last_word}]")
    if ordered[0].master_first_word != first_word:
        raise ValueError(
            f"assignments must start at {first_word}, got {ordered[0].master_first_word}"
        )
    for prev, cur in zip(ordered, ordered[1:]):
        if cur.master_first_word != prev.master_last_word + 1:
            raise ValueError(
                f"assignments must tile with no gap or overlap: "
                f"{prev.master_first_word}-{prev.master_last_word} then "
                f"{cur.master_first_word}-{cur.master_last_word}"
            )
    if ordered[-1].master_last_word != last_word:
        raise ValueError(
            f"assignments must end at {last_word}, got {ordered[-1].master_last_word}"
        )


def _decision_from_entry(key: str, entry: object) -> ConflictDecision:
    if not isinstance(entry, dict) or "assignments" not in entry:
        raise ValueError(f"conflict decision {key!r}: expected an object with 'assignments'")
    first_word = int(key.split(":", 1)[0])
    assignments = tuple(
        ConflictAssignment(a["master_first_word"], a["master_last_word"], a["recording_file"])
        for a in entry["assignments"]
    )
    last_word = max(a.master_last_word for a in assignments) if assignments else first_word
    validate_assignments(assignments, first_word, last_word)
    return ConflictDecision(assignments)


def load_conflict_decisions(path: Path) -> dict[str, ConflictDecision]:
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    return {key: _decision_from_entry(key, entry) for key, entry in data.items()}


def save_conflict_decision(
    path: Path,
    group_id: str,
    first_word: int,
    last_word: int,
    assignments: Sequence[ConflictAssignment],
) -> None:
    validate_assignments(assignments, first_word, last_word)
    path = Path(path)
    data: dict[str, object] = {}
    if path.exists():
        data = json.loads(path.read_text())
    data[group_id] = {
        "assignments": [
            {
                "master_first_word": a.master_first_word,
                "master_last_word": a.master_last_word,
                "recording_file": a.recording_file,
            }
            for a in assignments
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)
