"""
engine/phase1_timeline.py

Phase 1 timeline seam. Pure: takes each recording's already-collected
anchors and coarse alignment, and returns where every recording goes.

    1. Measure the one global speaking rate from every recording's
       anchors (engine/speaking_rate.py).
    2. Place each recording whole from its anchors at that rate
       (engine/recording_placement.py). Shift the timeline so nothing
       starts before zero.
    3. Recordings with no usable placement are unmatched. They are laid
       out back to back on one extra track (engine/audio_clip_planner.py).
    4. Assign every clip to a track (engine/track_assignment.py).

Reading the pickles and the audio files happens in run_phase1.py.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from utils.models import (
    MultitrackTimelinePlan,
    Recording,
    RecordingAlignment,
    RecordingPlacement,
)
from engine.audio_clip_planner import (
    make_placed_clip,
    make_unmatched_clips,
    origin_shift,
    shift_placement_to_origin,
)
from engine.recording_placement import (
    Anchor,
    build_recording_placement,
)
from engine.speaking_rate import SpeakingRate, measure_speaking_rate
from engine.track_assignment import assign_tracks


@dataclass(frozen=True)
class RecordingInput:
    recording: Recording
    recording_alignment: RecordingAlignment | None
    anchors: tuple[Anchor, ...]
    transcript_file: str


@dataclass(frozen=True)
class Phase1Timeline:
    speaking_rate: SpeakingRate | None
    placements: tuple[RecordingPlacement, ...]
    unmatched: tuple[str, ...]
    plan: MultitrackTimelinePlan
    warnings: tuple[str, ...]


NO_RATE_WARNING = (
    "No recording had enough anchors to measure a speaking rate; "
    "every recording is unmatched."
)


def _rate_samples(
    inputs: Sequence[RecordingInput],
) -> dict[str, list[tuple[int, float]]]:
    return {
        item.recording.recording_file: [
            (anchor.master_word, anchor.recording_time)
            for anchor in item.anchors
        ]
        for item in inputs
    }


def _unreliable_warnings(placements: Sequence[RecordingPlacement]) -> list[str]:
    return [
        f"Placement for {placement.recording_file} is unreliable: "
        f"fewer than half its anchors agree. Kept at its computed position."
        for placement in placements
        if not placement.reliable
    ]


def build_phase1_timeline(inputs: Sequence[RecordingInput]) -> Phase1Timeline:
    speaking_rate = measure_speaking_rate(_rate_samples(inputs))

    if speaking_rate is None:
        return _all_unmatched(inputs)

    seconds_per_word = 1.0 / speaking_rate.words_per_second

    placements: list[RecordingPlacement] = []
    unmatched_inputs: list[RecordingInput] = []

    for item in sorted(inputs, key=lambda i: i.recording.recording_file):
        placement = build_recording_placement(
            item.recording,
            item.recording_alignment,
            item.anchors,
            seconds_per_word,
        )
        if placement is None:
            unmatched_inputs.append(item)
        else:
            placements.append(placement)

    shift = origin_shift(placements)
    placements = shift_placement_to_origin(placements, shift)

    by_file = {item.recording.recording_file: item for item in inputs}
    placed_clips = [
        make_placed_clip(
            placement,
            duration=by_file[placement.recording_file].recording.duration,
            transcript_file=by_file[placement.recording_file].transcript_file,
        )
        for placement in placements
    ]
    unmatched_clips = make_unmatched_clips([
        (
            item.recording.recording_file,
            item.recording.duration,
            item.transcript_file,
        )
        for item in unmatched_inputs
    ])

    return Phase1Timeline(
        speaking_rate=speaking_rate,
        placements=tuple(placements),
        unmatched=tuple(item.recording.recording_file for item in unmatched_inputs),
        plan=assign_tracks(placed_clips, unmatched=unmatched_clips),
        warnings=tuple(_unreliable_warnings(placements)),
    )


def _all_unmatched(inputs: Sequence[RecordingInput]) -> Phase1Timeline:
    unmatched_clips = make_unmatched_clips([
        (item.recording.recording_file, item.recording.duration, item.transcript_file)
        for item in inputs
    ])
    return Phase1Timeline(
        speaking_rate=None,
        placements=(),
        unmatched=tuple(sorted(item.recording.recording_file for item in inputs)),
        plan=assign_tracks([], unmatched=unmatched_clips),
        warnings=(NO_RATE_WARNING,),
    )
