"""
engine/conflict_groups.py

Detects word-position conflicts: contiguous runs of master-script words
covered by the same set of two or more recordings. Reads only
SegmentAlignment.master_start/master_end (stable word positions, no
real-time-seconds drift), the same source Script Coverage's
renderWordCoverage grouping reads client-side -- this ports that merge
logic server-side for the overlap-compositing panel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from engine.recording_alignment_builder import is_usable_segment_alignment
from utils.models import SegmentAlignment


@dataclass(frozen=True)
class ConflictGroup:
    id: str
    first_word: int
    last_word: int
    recording_files: tuple[str, ...]


def _covering_recordings(alignments: Sequence[SegmentAlignment], word: int) -> tuple[str, ...]:
    return tuple(sorted(
        a.recording_file for a in alignments
        if is_usable_segment_alignment(a) and a.master_start <= word <= a.master_end
    ))


def group_conflicts(
    alignments: Sequence[SegmentAlignment], master_word_count: int
) -> list[ConflictGroup]:
    groups: list[ConflictGroup] = []
    open_start: int | None = None
    open_recordings: tuple[str, ...] | None = None

    def close(end: int) -> None:
        if open_start is not None and open_recordings is not None:
            groups.append(ConflictGroup(
                id=f"{open_start}:{json.dumps(list(open_recordings))}",
                first_word=open_start,
                last_word=end,
                recording_files=open_recordings,
            ))

    for word in range(master_word_count):
        covering = _covering_recordings(alignments, word)
        is_conflict = len(covering) >= 2
        if is_conflict and covering == open_recordings:
            continue
        close(word - 1)
        if is_conflict:
            open_start, open_recordings = word, covering
        else:
            open_start, open_recordings = None, None
    close(master_word_count - 1)
    return groups
