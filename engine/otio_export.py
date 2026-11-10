"""
engine/otio_export.py

Phase 1, Step 9 (Layer 2): convert a validated ExportTimeline into an
actual OpenTimelineIO Timeline object, and write it to a .otio file.

This is where real filesystem paths become external media references
-- everything before this point (engine/timeline_export.py) worked
purely with numbers (seconds, frames), never touching the filesystem.
Media EXISTENCE checking therefore lives here, not in
timeline_export.py, matching that module's own stated boundary
("create external media references" -- Step 9.5).

OTIO, not proprietary Resolve internals, is the first export target
(Step 9.24): editor-independent, represents tracks/clips/source
ranges/external media references, and DaVinci Resolve supports OTIO
import. .otio (not .otioz) is used -- referencing the existing source
recordings, not bundling/duplicating potentially large media files
(Step 9.25).

Two entry points, matching the same strict/result pattern used
throughout this stage:

    build_otio_timeline(export_timeline) -> otio.schema.Timeline
        Strict. Raises ValueError if ANY referenced media file is
        missing.

    build_otio_timeline_result(export_timeline) -> OtioBuildResult
        Graceful. A clip whose media is missing is excluded from the
        OTIO timeline (replaced with a same-duration Gap, so every
        later clip's timeline position is unaffected) and recorded in
        `missing_media` -- never a silently broken reference.

Both share one internal per-track builder (_build_otio_track) so the
strict/graceful behavior difference is a single flag, not two
separately-maintained copies of the same construction logic.
"""

from pathlib import Path

import opentimelineio as otio

from utils.models import ExportTimeline, ExportClip, OtioBuildResult

RECORDINGS_DIR = Path("RECORDINGS").resolve()


def path_to_media_reference(recording_file: str) -> otio.schema.ExternalReference:
    """
    Convert a recording_file path (relative or absolute, Windows or
    POSIX-style) into a proper file:// URI external media reference.

    recording_file values in this project are RELATIVE (e.g.
    "RECORDINGS\\New Recording 223.m4a", relative to wherever the
    pipeline is run from) -- Path.as_uri() requires an ABSOLUTE path
    (verified empirically: it raises ValueError on a relative path),
    so .resolve() happens first. This is real path/URI handling
    (correct percent-encoding of spaces/parentheses/etc.), never naive
    string concatenation like f"file:///{path}" (Step 9.29).

    recording_file ultimately originates from audio_file in
    Meta/Raw_Results/*.json (see engine/recording_loader.py) -- an
    external input boundary. A crafted "../../" path there must not
    resolve to a media reference outside RECORDINGS/, so containment
    is enforced here before the URI is built.
    """

    absolute_path = Path(recording_file).resolve()

    if RECORDINGS_DIR not in absolute_path.parents and absolute_path != RECORDINGS_DIR:
        raise ValueError(
            f"recording_file resolves outside RECORDINGS/: {recording_file!r} "
            f"-> {absolute_path}"
        )

    return otio.schema.ExternalReference(
        target_url=absolute_path.as_uri(),
    )


def _clip_name(clip: ExportClip) -> str:
    """
    Human-readable OTIO clip name.

    This is exactly the recording's own filename -- the same file
    you'd find in RECORDINGS/, nothing synthesized. Step 7 always
    places a WHOLE recording now, never a trimmed segment (see
    engine/audio_clip_planner.py's docstring), so there is no
    separate "segment" deliverable to name. `segment_ids` on
    ExportClip is internal provenance only (which WhisperX chunk
    anchored this recording's placement back in Step 2) -- it must
    never be folded into a displayed name, since doing so implies a
    distinct file exists that doesn't (e.g. a prior version of this
    function produced names like "New Recording 208_segment_0",
    which isn't a real file anywhere).
    """

    return Path(clip.recording_file).name


def _build_otio_clip(clip: ExportClip, fps: float) -> otio.schema.Clip:
    """
    One ExportClip -> one OTIO Clip.

    RationalTime's `rate` argument must be the actual fps -- a
    RationalTime(value=300, rate=1.0) means "300 seconds", NOT
    "frame 300 at some other rate" (verified empirically: rate=1.0
    with a frame-count value silently produces a duration 1/fps times
    too LARGE). rate=fps is what makes `value` a genuine frame count.

    Source range uses start_time + DURATION (frame count), never the
    end frame itself as if it were a duration (Step 9.27).
    """

    source_duration_frames = clip.source_end_frame - clip.source_start_frame

    source_range = otio.opentime.TimeRange(
        start_time=otio.opentime.RationalTime(
            clip.source_start_frame, rate=fps
        ),
        duration=otio.opentime.RationalTime(
            source_duration_frames, rate=fps
        ),
    )

    media_reference = path_to_media_reference(clip.recording_file)
    # Every clip is the whole file, [0, end], so the end frame is the
    # file's full length. Editors (Premiere's xmeml import in particular)
    # need the media's available range to be set.
    media_reference.available_range = otio.opentime.TimeRange(
        start_time=otio.opentime.RationalTime(0, rate=fps),
        duration=otio.opentime.RationalTime(clip.source_end_frame, rate=fps),
    )

    return otio.schema.Clip(
        name=_clip_name(clip),
        media_reference=media_reference,
        source_range=source_range,
        # Informational only (not cut boundaries) -- visible in Resolve's
        # clip metadata and in any OTIO inspector.
        metadata={
            "whisperx_alignment": {
                "master_first_word": clip.master_first_word,
                "master_last_word": clip.master_last_word,
                "transcript_file": clip.transcript_file,
                "role": clip.reason,
            }
        },
    )


def _build_otio_gap(duration_frames: int, fps: float) -> otio.schema.Gap:
    return otio.schema.Gap(
        source_range=otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(0, rate=fps),
            duration=otio.opentime.RationalTime(duration_frames, rate=fps),
        )
    )


def _build_otio_track(
    export_track,
    fps: float,
    skip_missing_media: bool,
) -> tuple[otio.schema.Track, list[str], int, int]:
    """
    Shared per-track builder used by both build_otio_timeline()
    (strict) and build_otio_timeline_result() (graceful) -- the only
    behavioral difference between them is whether a missing-media
    clip raises immediately (skip_missing_media=False) or gets
    swapped for a same-duration Gap and recorded
    (skip_missing_media=True), so that difference is a single flag
    here rather than two separately-maintained copies of this logic.

    OTIO tracks are inherently sequential -- each clip's timeline
    position is implied by the cumulative duration of everything
    before it, not an arbitrary absolute position -- so a genuine
    editorial GAP between two clips (Step 9.32) must be represented
    explicitly with an otio.schema.Gap of the correct frame duration,
    or every following clip would silently shift earlier.

    Returns (track, missing_media_files, clips_written, clips_skipped).
    """

    track = otio.schema.Track(
        name="",  # Step 9.34: naming ("A1"/"A2") is an
                  # export-configuration concern applied by the
                  # driver script, not hard-coded here. Empty string,
                  # not None -- otio.schema.Track's constructor
                  # requires a str (verified empirically: name=None
                  # raises TypeError).
        kind=otio.schema.TrackKind.Audio,
    )

    missing: list[str] = []
    clips_written = 0
    clips_skipped = 0

    # MUST start at the shared global timeline origin (0), not the
    # first clip's own timeline_start_frame -- every track in the
    # export needs to align to the SAME absolute origin (Step 9.22),
    # and a Track's first child otherwise plays at the track's OWN
    # local time 0 regardless of what frame number the clip data
    # claims. Starting cursor_frame here from the first clip's own
    # start silently ate the leading gap and misaligned every track
    # relative to the master timeline -- caught by testing, not
    # obvious from reading the code.
    cursor_frame = 0

    for clip in export_track.clips:

        if clip.timeline_start_frame > cursor_frame:
            gap_duration = clip.timeline_start_frame - cursor_frame
            track.append(_build_otio_gap(gap_duration, fps))

        clip_duration_frames = clip.timeline_end_frame - clip.timeline_start_frame
        media_exists = Path(clip.recording_file).exists()

        if not media_exists:
            if not skip_missing_media:
                raise ValueError(
                    f"Source media does not exist: {clip.recording_file}"
                )

            missing.append(clip.recording_file)
            clips_skipped += 1
            # Same-duration Gap in place of the missing clip, so
            # every later clip on this track keeps its correct
            # timeline position rather than silently shifting earlier.
            track.append(_build_otio_gap(clip_duration_frames, fps))

        else:
            track.append(_build_otio_clip(clip, fps))
            clips_written += 1

        cursor_frame = clip.timeline_end_frame

    return track, missing, clips_written, clips_skipped


def build_otio_timeline(export_timeline: ExportTimeline) -> otio.schema.Timeline:
    """
    Strict conversion. Raises ValueError if ANY referenced recording
    file does not exist on disk (Step 9.30) -- checked for every clip
    up front, so the error reports the FULL list of missing files at
    once rather than stopping at the first one. Never writes a
    silently broken media reference.

    Most callers should use build_otio_timeline_result() instead --
    see that function for why this stage shouldn't abort the whole
    export over one missing file.
    """

    missing = [
        clip.recording_file
        for track in export_timeline.tracks
        for clip in track.clips
        if not Path(clip.recording_file).exists()
    ]

    if missing:
        unique_missing = sorted(set(missing))
        raise ValueError(
            "Source media does not exist for "
            f"{len(unique_missing)} recording(s):\n"
            + "\n".join(f"  - {path}" for path in unique_missing)
        )

    timeline = otio.schema.Timeline(name=export_timeline.name)

    for export_track in export_timeline.tracks:
        track, _missing, _written, _skipped = _build_otio_track(
            export_track, export_timeline.fps, skip_missing_media=False,
        )
        timeline.tracks.append(track)

    return timeline


def build_otio_timeline_result(export_timeline: ExportTimeline) -> OtioBuildResult:
    """
    Graceful conversion. A clip whose media file is missing is
    excluded from the resulting OTIO timeline (replaced with a
    same-duration Gap, preserving every other clip's real timeline
    position) and recorded in `missing_media` -- the rest of the
    export still proceeds.
    """

    timeline = otio.schema.Timeline(name=export_timeline.name)

    all_missing: list[str] = []
    total_written = 0
    total_skipped = 0

    for export_track in export_timeline.tracks:

        track, missing, written, skipped = _build_otio_track(
            export_track, export_timeline.fps, skip_missing_media=True,
        )

        timeline.tracks.append(track)
        all_missing.extend(missing)
        total_written += written
        total_skipped += skipped

    return OtioBuildResult(
        otio_timeline=timeline,
        clips_written=total_written,
        clips_skipped=total_skipped,
        missing_media=sorted(set(all_missing)),
        errors=[],
    )


def write_otio(otio_timeline: otio.schema.Timeline, path: str) -> None:
    """
    Serialize an OTIO Timeline to a .otio file. Thin wrapper purely
    so callers don't need to import opentimelineio themselves.
    """

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(otio_timeline, str(path))

XMEML_ADAPTER = "fcp_xml"


def write_xmeml(otio_timeline: otio.schema.Timeline, path: str) -> None:
    """
    Serialize the same OTIO Timeline as Final Cut 7 XML (xmeml), the
    format Premiere Pro imports. Needs the otio-fcp-adapter package.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(otio_timeline, str(path), adapter_name=XMEML_ADAPTER)
