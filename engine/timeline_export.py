"""
engine/timeline_export.py

Phase 1, Step 9 (Layer 1): validate a MultitrackTimelinePlan and
convert it into a frame-space ExportTimeline.

This is a pure translation layer, not another alignment layer. It
must never:

    - run WhisperX
    - run Edlib
    - generate or verify candidates
    - recalculate placement
    - move recordings
    - re-score candidates or select new winners
    - fill gaps
    - stretch audio
    - alter source timing

Everything before this stage has already decided the correct source
and timeline coordinates, in SECONDS. This module's only job is:

    1. Independently re-validate those seconds-space coordinates --
       never assume Step 8 passed, therefore this input is correct
       (Step 9.42).
    2. Convert seconds to frames, centrally, via seconds_to_frame() --
       never scattered ad hoc round(seconds * fps) calls.
    3. Independently re-validate the FRAME-space coordinates -- frame
       rounding is a genuinely new transformation that can introduce
       problems (e.g. two clips separated by less than one frame in
       continuous time landing on the same frame boundary) that
       didn't exist in the seconds-space input.

Two entry points, following the same strict/result pattern already
established in engine/audio_clip_planner.py (Step 7):

    build_export_plan(track_plan, settings) -> ExportTimeline
        Strict. Raises ValueError on ANY validation failure.

    build_export_plan_result(track_plan, settings) -> ExportPlanResult
        Graceful. Never raises for per-clip problems; attempts every
        clip independently. A same-track overlap excludes the whole
        affected track (not one arbitrarily-chosen clip) from the
        result -- see ExportPlanResult's docstring in utils/models.py
        for why.
"""

import math

from utils.models import (
    AudioClipPlan,
    MultitrackTimelinePlan,
    TimelineExportSettings,
    ExportClip,
    ExportTrack,
    ExportTimeline,
    ExportClipResult,
    ExportPlanResult,
)


# Tolerance for the seconds-space source/timeline duration invariant,
# checked BEFORE frame conversion (Step 9.18). Same value and same
# reasoning as Step 7's DURATION_TOLERANCE -- this mostly re-confirms
# an invariant Step 7 already enforced, since Step 9.42 says never
# assume that's still true by the time it reaches here.
DURATION_TOLERANCE = 0.001

# After frame conversion, source and timeline frame durations should
# normally match exactly. A difference of up to this many frames is
# rounding noise and is absorbed (the source end is snapped to the
# timeline duration -- see build_export_clip()); anything more is a
# hard error (Step 9.20).
FRAME_DURATION_WARNING_THRESHOLD = 1


# --------------------------------------------------
# Frame conversion (Step 9.9) -- the ONLY place seconds<->frames math
# happens in this codebase.
# --------------------------------------------------

def seconds_to_frame(seconds: float, fps: float) -> int:
    return round(seconds * fps)


def frame_to_seconds(frame: int, fps: float) -> float:
    return frame / fps


def _validate_fps(fps: float) -> None:
    """D23: fps is a user option with no default; reject nan, inf, <= 0."""

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            f"settings.fps must be a finite number > 0, got {fps!r}."
        )


# --------------------------------------------------
# Single-clip conversion (strict)
# --------------------------------------------------

def build_export_clip(
    clip: AudioClipPlan,
    track_index: int,
    settings: TimelineExportSettings,
) -> ExportClip:
    """
    Strict single-clip conversion: validates the clip's seconds-space
    ranges, converts to frames, and validates the resulting
    frame-space ranges and duration compatibility.

    Raises ValueError on any failure. Does NOT check same-track
    overlap -- that's inherently a cross-clip property, checked
    separately by _validate_track_overlap() once every clip on a
    track has been converted.
    """

    # --- Step 9.16: source range validation ---
    if clip.source_start < 0:
        raise ValueError(
            f"{clip.recording_file}: source_start ({clip.source_start}) "
            f"is negative. Not clamped to 0 -- that would hide an "
            f"upstream placement/editorial error."
        )

    if clip.source_end <= clip.source_start:
        raise ValueError(
            f"{clip.recording_file}: source_end ({clip.source_end}) is "
            f"not after source_start ({clip.source_start})."
        )

    # --- Step 9.17/9.22: timeline range validation ---
    if clip.timeline_start < 0 and not settings.allow_negative_timeline:
        raise ValueError(
            f"{clip.recording_file}: timeline_start "
            f"({clip.timeline_start}) is negative and "
            f"settings.allow_negative_timeline is False. Not silently "
            f"shifted -- that would alter the upstream alignment "
            f"result."
        )

    if clip.timeline_end <= clip.timeline_start:
        raise ValueError(
            f"{clip.recording_file}: timeline_end ({clip.timeline_end}) "
            f"is not after timeline_start ({clip.timeline_start})."
        )

    # --- Step 9.18: duration invariant (seconds, pre-frame) ---
    source_duration = clip.source_end - clip.source_start
    timeline_duration = clip.timeline_end - clip.timeline_start

    if abs(source_duration - timeline_duration) > DURATION_TOLERANCE:
        raise ValueError(
            f"{clip.recording_file}: source_duration "
            f"({source_duration:.3f}) and timeline_duration "
            f"({timeline_duration:.3f}) differ by more than tolerance "
            f"({DURATION_TOLERANCE}) -- this would imply "
            f"time-stretching, which this stage never does."
        )

    # --- Step 9.9: frame conversion, centralized ---
    source_start_frame = seconds_to_frame(clip.source_start, settings.fps)
    source_end_frame = seconds_to_frame(clip.source_end, settings.fps)
    timeline_start_frame = seconds_to_frame(clip.timeline_start, settings.fps)
    timeline_end_frame = seconds_to_frame(clip.timeline_end, settings.fps)

    # --- Step 9.20: frame-space validation ---
    if source_end_frame <= source_start_frame:
        raise ValueError(
            f"{clip.recording_file}: source frame range "
            f"[{source_start_frame}, {source_end_frame}) is empty or "
            f"inverted after rounding to {settings.fps} fps."
        )

    if timeline_end_frame <= timeline_start_frame:
        raise ValueError(
            f"{clip.recording_file}: timeline frame range "
            f"[{timeline_start_frame}, {timeline_end_frame}) is empty "
            f"or inverted after rounding to {settings.fps} fps."
        )

    source_frame_duration = source_end_frame - source_start_frame
    timeline_frame_duration = timeline_end_frame - timeline_start_frame
    frame_diff = abs(source_frame_duration - timeline_frame_duration)

    if frame_diff > FRAME_DURATION_WARNING_THRESHOLD:
        raise ValueError(
            f"{clip.recording_file}: source frame duration "
            f"({source_frame_duration}) and timeline frame duration "
            f"({timeline_frame_duration}) differ by {frame_diff} "
            f"frames -- more than the "
            f"{FRAME_DURATION_WARNING_THRESHOLD}-frame rounding "
            f"tolerance. Never compensated by changing playback speed."
        )

    # A 1-frame diff is independent-rounding noise, but it must not
    # survive into the export: OTIO places each clip by its SOURCE
    # duration while the track's gaps are computed from TIMELINE
    # frames, so every mismatched clip shifted everything after it on
    # its track (measured: up to 4 frames of accumulated drift, which
    # pulled 45/74 alternates off their primary's start). The timeline
    # range is what Steps 7/8 decided, so it wins; the source end moves
    # by at most this one frame.
    source_end_frame = source_start_frame + timeline_frame_duration

    return ExportClip(
        recording_file=clip.recording_file,
        source_start_frame=source_start_frame,
        source_end_frame=source_end_frame,
        timeline_start_frame=timeline_start_frame,
        timeline_end_frame=timeline_end_frame,
        track_index=track_index,
        source_start_seconds=clip.source_start,
        source_end_seconds=clip.source_end,
        timeline_start_seconds=clip.timeline_start,
        timeline_end_seconds=clip.timeline_end,
        segment_ids=list(clip.segment_ids),
        reason=clip.reason,
        master_first_word=clip.master_first_word,
        master_last_word=clip.master_last_word,
        transcript_file=clip.transcript_file,
    )


def build_export_clip_result(
    clip: AudioClipPlan,
    track_index: int,
    settings: TimelineExportSettings,
) -> ExportClipResult:
    """
    Never raises. Wraps build_export_clip() so a batch run can report
    every problematic clip instead of stopping at the first one --
    same pattern as Step 7's build_audio_clip_plan_result().
    """

    try:
        export_clip = build_export_clip(clip, track_index, settings)
        errors: list[str] = []
    except ValueError as error:
        export_clip = None
        errors = [str(error)]

    return ExportClipResult(
        recording_file=clip.recording_file,
        track_index=track_index,
        timeline_start_seconds=clip.timeline_start,
        timeline_end_seconds=clip.timeline_end,
        clip=export_clip,
        errors=errors,
        warnings=[],
    )


# --------------------------------------------------
# Cross-clip validation (Step 9.15 track check, Step 9.21 frame-space
# re-check)
# --------------------------------------------------

def _validate_track_overlap(clips: list[ExportClip]) -> list[str]:
    """
    Independently re-checks the no-overlap invariant on one track's
    clips, in BOTH seconds and frame space.

    Seconds-space overlap should be impossible if Step 8
    (engine/track_assignment.py) ran correctly -- Step 9.42 is
    explicit that this stage must never assume that anyway.

    The frame-space check is a defensive regression guard, not
    something that can currently fire independently of the
    seconds-space check: round() is monotonic (a <= b implies
    round(a) <= round(b) for any a, b), and every clip's frame
    boundaries here are produced by independently rounding that
    clip's OWN seconds value with the same function -- so if two
    clips don't overlap in seconds, their rounded frame boundaries
    provably can't overlap either (verified empirically across
    200,000 randomized boundary pairs during development, not just
    argued abstractly). This check is kept anyway because it costs
    nothing and protects against a future change to the frame-
    conversion approach (e.g. computing an end frame from a separately
    -rounded duration instead of independently rounding the end
    timestamp) that would NOT have this safety property.

    Returns a list of human-readable error strings; empty if no
    overlap found. Never raises -- callers decide what to do with a
    detected overlap.
    """

    errors: list[str] = []

    ordered = sorted(clips, key=lambda c: c.timeline_start_frame)

    for previous, current in zip(ordered, ordered[1:]):

        if previous.timeline_end_seconds > current.timeline_start_seconds:
            errors.append(
                f"Track {current.track_index}: SECONDS-space overlap -- "
                f"{previous.recording_file} ends at "
                f"{previous.timeline_end_seconds:.3f}s but "
                f"{current.recording_file} starts at "
                f"{current.timeline_start_seconds:.3f}s. This should be "
                f"impossible if Step 8 ran correctly; treat as an "
                f"upstream bug, not an export-layer issue."
            )

        if previous.timeline_end_frame > current.timeline_start_frame:
            errors.append(
                f"Track {current.track_index}: FRAME-space overlap -- "
                f"{previous.recording_file} ends at frame "
                f"{previous.timeline_end_frame} but "
                f"{current.recording_file} starts at frame "
                f"{current.timeline_start_frame}. These clips did NOT "
                f"overlap in continuous seconds -- this is frame-"
                f"rounding quantization at frame "
                f"{previous.timeline_end_frame}, not an upstream "
                f"alignment problem."
            )

    return errors


# --------------------------------------------------
# Public entry points
# --------------------------------------------------

def build_export_plan(
    track_plan: MultitrackTimelinePlan,
    settings: TimelineExportSettings,
) -> ExportTimeline:
    """
    Strict conversion. Raises ValueError on ANY validation failure --
    a bad clip, a same-track overlap (seconds or frame space), or a
    malformed top-level timeline extent.

    Most callers should use build_export_plan_result() instead -- see
    that function for why this stage shouldn't abort the whole export
    over one bad clip or one bad track.

    D23: settings.fps must be finite and > 0 (ValueError naming `fps`).
    """

    _validate_fps(settings.fps)

    if track_plan.timeline_end < track_plan.timeline_start:
        raise ValueError(
            f"MultitrackTimelinePlan.timeline_end "
            f"({track_plan.timeline_end}) is before timeline_start "
            f"({track_plan.timeline_start})."
        )

    export_tracks: list[ExportTrack] = []

    for track in track_plan.tracks:

        export_clips = [
            build_export_clip(clip, track.track_index, settings)
            for clip in track.clips
        ]

        overlap_errors = _validate_track_overlap(export_clips)

        if overlap_errors:
            raise ValueError(
                f"Track {track.track_index} has overlapping clips:\n"
                + "\n".join(f"  - {error}" for error in overlap_errors)
            )

        export_clips.sort(key=lambda c: c.timeline_start_frame)

        export_tracks.append(
            ExportTrack(track_index=track.track_index, clips=export_clips)
        )

    return ExportTimeline(
        name=settings.timeline_name,
        fps=settings.fps,
        timeline_start_frame=seconds_to_frame(
            track_plan.timeline_start, settings.fps
        ),
        timeline_end_frame=seconds_to_frame(
            track_plan.timeline_end, settings.fps
        ),
        timeline_start_seconds=track_plan.timeline_start,
        timeline_end_seconds=track_plan.timeline_end,
        tracks=export_tracks,
    )


def build_export_plan_result(
    track_plan: MultitrackTimelinePlan,
    settings: TimelineExportSettings,
) -> ExportPlanResult:
    """
    Graceful conversion. Every clip is attempted independently and
    reported in `clip_results` regardless of outcome -- one bad clip
    never aborts the batch.

    A bad settings.fps (nan, inf, <= 0) RAISES ValueError instead: it is
    a global setting problem, while per-clip problems still go through
    the result.

    A track-level overlap (seconds or frame space) is different: it's
    not attributable to one bad clip, so rather than guessing which
    of two colliding clips to keep, the ENTIRE TRACK is excluded from
    the resulting `export_timeline` and the collision is recorded in
    `errors` -- silently dropping one side would hide exactly the
    kind of upstream error this project has consistently refused to
    paper over.

    `export_timeline` is None only if the top-level timeline extent
    itself is malformed -- that's not "some clips are bad", it's
    "there is no valid coordinate system to place anything in".
    """

    _validate_fps(settings.fps)  # invalid settings are not a per-clip problem

    errors: list[str] = []
    warnings: list[str] = []
    clip_results: list[ExportClipResult] = []

    if track_plan.timeline_end < track_plan.timeline_start:
        errors.append(
            f"MultitrackTimelinePlan.timeline_end "
            f"({track_plan.timeline_end}) is before timeline_start "
            f"({track_plan.timeline_start}) -- cannot build any export "
            f"timeline."
        )
        return ExportPlanResult(
            export_timeline=None,
            clip_results=clip_results,
            errors=errors,
            warnings=warnings,
        )

    export_tracks: list[ExportTrack] = []

    for track in track_plan.tracks:

        track_clip_results = [
            build_export_clip_result(clip, track.track_index, settings)
            for clip in track.clips
        ]
        clip_results.extend(track_clip_results)

        for result in track_clip_results:
            warnings.extend(result.warnings)

        good_clips = [
            result.clip for result in track_clip_results
            if result.clip is not None
        ]

        overlap_errors = _validate_track_overlap(good_clips)

        if overlap_errors:
            errors.extend(overlap_errors)
            errors.append(
                f"Track {track.track_index} excluded from the export "
                f"timeline entirely due to the overlap(s) above."
            )
            continue

        good_clips.sort(key=lambda c: c.timeline_start_frame)

        export_tracks.append(
            ExportTrack(track_index=track.track_index, clips=good_clips)
        )

    export_timeline = ExportTimeline(
        name=settings.timeline_name,
        fps=settings.fps,
        timeline_start_frame=seconds_to_frame(
            track_plan.timeline_start, settings.fps
        ),
        timeline_end_frame=seconds_to_frame(
            track_plan.timeline_end, settings.fps
        ),
        timeline_start_seconds=track_plan.timeline_start,
        timeline_end_seconds=track_plan.timeline_end,
        tracks=export_tracks,
    )

    return ExportPlanResult(
        export_timeline=export_timeline,
        clip_results=clip_results,
        errors=errors,
        warnings=warnings,
    )