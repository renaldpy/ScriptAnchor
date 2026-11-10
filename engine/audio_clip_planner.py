"""
engine/audio_clip_planner.py

Phase 1: turn placements into audio clip plans.

Every clip is one WHOLE recording. Its source range is always
[0, duration], so nothing is trimmed. Only its position on the timeline
varies:

    placed     -- at the timeline start its anchors imply
    unmatched  -- back to back from 0 on one shared track, in file-name
                  order (see engine/track_assignment.py)

This module opens no files and chooses no tracks.
"""

from collections.abc import Sequence
import dataclasses

from utils.models import AudioClipPlan, RecordingPlacement

PLACED_REASON = "placed"
UNMATCHED_REASON = "unmatched"


def make_clip(
    recording_file: str,
    timeline_start: float,
    duration: float,
    reason: str,
    confidence: float | None = None,
    master_first_word: int | None = None,
    master_last_word: int | None = None,
    transcript_file: str = "",
) -> AudioClipPlan:
    timeline_end = round(timeline_start + duration, 3)
    return AudioClipPlan(
        recording_file=recording_file,
        source_start=0.0,
        source_end=duration,
        timeline_start=timeline_start,
        timeline_end=timeline_end,
        source_duration=duration,
        timeline_duration=round(timeline_end - timeline_start, 3),
        segment_ids=[],
        confidence=confidence,
        reason=reason,
        master_first_word=master_first_word,
        master_last_word=master_last_word,
        transcript_file=transcript_file,
    )


def make_placed_clip(
    placement: RecordingPlacement,
    duration: float,
    transcript_file: str,
) -> AudioClipPlan:
    return make_clip(
        recording_file=placement.recording_file,
        timeline_start=placement.timeline_start,
        duration=duration,
        reason=PLACED_REASON,
        confidence=placement.confidence,
        master_first_word=placement.master_first_word,
        master_last_word=placement.master_last_word,
        transcript_file=transcript_file,
    )


def make_unmatched_clips(
    recordings: Sequence[tuple[str, float, str]],
) -> list[AudioClipPlan]:
    """
    `recordings` is (recording_file, duration, transcript_file). They
    are laid out back to back from 0, in file-name order, so they can
    share one track without overlapping.
    """
    clips: list[AudioClipPlan] = []
    cursor = 0.0

    for recording_file, duration, transcript_file in sorted(recordings):
        clips.append(
            make_clip(
                recording_file=recording_file,
                timeline_start=round(cursor, 3),
                duration=duration,
                reason=UNMATCHED_REASON,
                transcript_file=transcript_file,
            )
        )
        cursor += duration

    return clips


def shift_placement_to_origin(
    placements: Sequence[RecordingPlacement],
    shift: float,
) -> list[RecordingPlacement]:
    """Apply the same shift to the placements' report fields."""
    return [
        dataclasses.replace(
            placement,
            timeline_start=round(placement.timeline_start + shift, 3),
            timeline_end=round(placement.timeline_end + shift, 3),
        )
        for placement in placements
    ]


def origin_shift(placements: Sequence[RecordingPlacement]) -> float:
    """How far every placement must move so none starts before zero."""
    if not placements:
        return 0.0
    earliest = min(placement.timeline_start for placement in placements)
    return -earliest if earliest < 0 else 0.0
