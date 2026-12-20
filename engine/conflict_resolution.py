"""
engine/conflict_resolution.py

Turns an editor's saved conflict decisions into a revised clip list: a
word-position-to-real-time lookup over each recording's own Anchors
(engine.recording_placement.Anchor), then the splice itself.
"""

from __future__ import annotations

import dataclasses
from typing import Mapping, Optional, Sequence

from engine.conflict_groups import ConflictGroup
from engine.recording_placement import Anchor
from utils.conflict_decisions_file import ConflictDecision
from utils.models import AudioClipPlan


def word_time(anchors: Sequence[Anchor], master_word: int) -> Optional[float]:
    best: Optional[Anchor] = None
    for anchor in anchors:
        if anchor.master_word != master_word:
            continue
        if best is None or anchor.weight > best.weight:
            best = anchor
    return best.recording_time if best is not None else None


def timeline_position(
    clip: AudioClipPlan, anchors: Sequence[Anchor], master_word: int
) -> Optional[float]:
    time = word_time(anchors, master_word)
    if time is None:
        return None
    return clip.timeline_start + (time - clip.source_start)


def _new_clip(recording_file: str, source_start: float, source_end: float,
              timeline_start: float) -> AudioClipPlan:
    duration = source_end - source_start
    return AudioClipPlan(
        recording_file=recording_file,
        source_start=source_start, source_end=source_end,
        timeline_start=timeline_start, timeline_end=timeline_start + duration,
        source_duration=duration, timeline_duration=duration,
        segment_ids=[], confidence=None, reason="overlap-compositing panel",
        master_first_word=None, master_last_word=None, transcript_file="",
    )


def apply_conflict_decisions(
    clips: Sequence[AudioClipPlan],
    groups: Sequence[ConflictGroup],
    decisions: Mapping[str, ConflictDecision],
    anchors_by_recording: Mapping[str, Sequence[Anchor]],
) -> tuple[AudioClipPlan, ...]:
    working = list(clips)

    for group in sorted(groups, key=lambda g: g.first_word):
        decision = decisions.get(group.id)
        if decision is None:
            continue

        originals = [c for c in working if c.recording_file in group.recording_files]
        anchor_clip = min(originals, key=lambda c: c.recording_file)
        anchor_anchors = anchors_by_recording[anchor_clip.recording_file]

        start = timeline_position(anchor_clip, anchor_anchors, group.first_word)
        if start is None:
            raise ValueError(f"conflict {group.id}: no anchor for its own first word")
        end = timeline_position(anchor_clip, anchor_anchors, group.last_word + 1)
        if end is None:
            end = anchor_clip.timeline_end

        assignments = sorted(decision.assignments, key=lambda a: a.master_first_word)
        new_clips: list[AudioClipPlan] = []
        cursor = start
        for index, assignment in enumerate(assignments):
            recording_anchors = anchors_by_recording[assignment.recording_file]
            source_start = word_time(recording_anchors, assignment.master_first_word)
            if source_start is None:
                raise ValueError(
                    f"conflict {group.id}: no anchor for word {assignment.master_first_word} "
                    f"in {assignment.recording_file}"
                )
            source_end = word_time(recording_anchors, assignment.master_last_word + 1)
            if source_end is None:
                if index == len(assignments) - 1:
                    source_end = source_start + (end - cursor)
                else:
                    raise ValueError(
                        f"conflict {group.id}: no anchor for word "
                        f"{assignment.master_last_word + 1} in {assignment.recording_file}"
                    )
            new_clip = _new_clip(assignment.recording_file, source_start, source_end, cursor)
            new_clips.append(new_clip)
            cursor = new_clip.timeline_end

        delta = cursor - end
        original_ids = {id(c) for c in originals}
        working = [c for c in working if id(c) not in original_ids]
        working.extend(new_clips)
        if delta:
            working = [
                dataclasses.replace(c, timeline_start=c.timeline_start + delta,
                                     timeline_end=c.timeline_end + delta)
                if c.timeline_start >= end else c
                for c in working
            ]

    working.sort(key=lambda c: c.timeline_start)
    return tuple(working)
