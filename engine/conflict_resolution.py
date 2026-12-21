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
from utils.conflict_decisions_file import ConflictDecision, validate_assignments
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


def _clip_for_word_time(
    clips: Sequence[AudioClipPlan], recording_file: str, source_time: float
) -> Optional[AudioClipPlan]:
    for clip in clips:
        if clip.recording_file == recording_file and clip.source_start <= source_time < clip.source_end:
            return clip
    return None


def _max_anchored_word(anchors: Sequence[Anchor]) -> int:
    return max((anchor.master_word for anchor in anchors), default=-1)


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
        try:
            validate_assignments(decision.assignments, group.first_word, group.last_word)
        except ValueError:
            # A saved decision whose word range no longer matches this group
            # (segment alignment re-ran since it was saved) is stale: treat
            # the conflict as unresolved rather than apply it partially.
            continue

        anchor_clip: Optional[AudioClipPlan] = None
        anchor_recording: Optional[str] = None
        for recording_file in sorted(group.recording_files):
            recording_anchors = anchors_by_recording.get(recording_file, ())
            source_time = word_time(recording_anchors, group.first_word)
            if source_time is None:
                continue
            clip = _clip_for_word_time(working, recording_file, source_time)
            if clip is not None:
                anchor_clip, anchor_recording = clip, recording_file
                break
        if anchor_clip is None or anchor_recording is None:
            raise ValueError(f"conflict {group.id}: no anchor for its own first word")

        anchor_anchors = anchors_by_recording[anchor_recording]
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
            recording_anchors = anchors_by_recording.get(assignment.recording_file)
            if recording_anchors is None:
                raise ValueError(
                    f"conflict {group.id}: no anchors at all for {assignment.recording_file}"
                )
            source_start = word_time(recording_anchors, assignment.master_first_word)
            if source_start is None:
                raise ValueError(
                    f"conflict {group.id}: no anchor for word {assignment.master_first_word} "
                    f"in {assignment.recording_file}"
                )
            source_end = word_time(recording_anchors, assignment.master_last_word + 1)
            if source_end is None:
                is_last_anchored_word = (
                    assignment.master_last_word >= _max_anchored_word(recording_anchors)
                )
                if index == len(assignments) - 1 and is_last_anchored_word:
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
        kept: list[AudioClipPlan] = []
        for clip in working:
            if clip.recording_file not in group.recording_files:
                kept.append(clip)
                continue
            if clip.timeline_end <= start or clip.timeline_start >= end:
                kept.append(clip)
                continue
            # This clip overlaps the conflict span: keep the parts outside
            # [start, end) at their original in/out points, drop only the
            # middle (replaced below by the decision's new clips).
            if clip.timeline_start < start:
                before_duration = start - clip.timeline_start
                kept.append(dataclasses.replace(
                    clip, timeline_end=start,
                    source_end=clip.source_start + before_duration,
                    timeline_duration=before_duration, source_duration=before_duration,
                ))
            if clip.timeline_end > end:
                after_duration = clip.timeline_end - end
                source_offset = end - clip.timeline_start
                kept.append(dataclasses.replace(
                    clip, timeline_start=end,
                    source_start=clip.source_start + source_offset,
                    timeline_duration=after_duration, source_duration=after_duration,
                ))

        if delta:
            kept = [
                dataclasses.replace(clip, timeline_start=clip.timeline_start + delta,
                                     timeline_end=clip.timeline_end + delta)
                if clip.timeline_start >= end else clip
                for clip in kept
            ]
        working = kept + new_clips

    working.sort(key=lambda c: c.timeline_start)
    return tuple(working)
