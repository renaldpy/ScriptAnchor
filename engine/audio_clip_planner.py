"""
engine/audio_clip_planner.py

Phase 1, Step 7: Convert the Editorial Timeline into Audio Clip Plans.

============================================================
REDESIGNED for whole-recording placement (see
engine/recording_timeline_layout.py and engine/editorial_timeline.py's
docstrings)
============================================================
Every TimelineSelection now corresponds to exactly one WHOLE
recording -- Step 6 no longer trims anything. So the source range for
every clip is trivial: the recording's own full duration, [0, its
real end], never a sub-range.

What this module still has to work out is TIMELINE position, and
that's genuinely two different problems depending on a selection's
role:

--------------------------------------------------
PRIMARIES (reason in {"single_available", "primary"})
--------------------------------------------------
Laid out back-to-back in script order -- literal sequential
concatenation of the selected real audio, exactly as before: whichever
recording covers the first part of the script plays first, then
whatever covers the next part picks up immediately after. Gap
selections don't advance the cursor -- there's no real duration to
reserve for content nobody read.

--------------------------------------------------
ALTERNATES (reason == "alternate")
--------------------------------------------------
An alternate is a competing take for the SAME moment in the edit as
whatever recording won that overlap cluster as primary -- it must NOT
consume additional real time in the main sequence (that would just
play the same script content twice in a row). Instead, an alternate
is placed at the SAME timeline_start as its primary counterpart,
running for its own full real duration from there. Its duration is
NOT stretched or trimmed to match the primary's -- different takes
legitimately run different lengths; Step 8
(engine/track_assignment.py) is what puts it on a separate track
precisely so this never needs to be reconciled here. An alternate is
matched to its primary by which one it overlaps in WORD-POSITION
space (both came from the same overlap cluster in Step 6).

This module still explicitly does NOT:

    - open, cut, or reference actual audio files
    - stretch or time-remap anything (a clip's own source_duration
      always equals its own timeline_duration, by construction)
    - assign tracks
    - resolve duplicates (Step 6 already ranked them; this module
      never chooses a winner)
    - generate FFmpeg commands, OTIO, XML, or AAF
    - convert seconds to frames or assume a sample rate

INPUT
    EditorialTimeline      (word-position units)
    list[TimelineSegment]  (e.g. GlobalTimelineMap.segments -- needed
                             to look up each selection's whole-
                             recording real duration)

OUTPUT
    TimelinePlan            (real-seconds units)
"""

from utils.models import (
    TimelineSegment,
    EditorialTimeline,
    TimelineSelection,
    AudioClipPlan,
    AudioClipPlanResult,
    TimelinePlan,
)


def _build_clip(
    selection: TimelineSelection,
    segment: TimelineSegment,
    timeline_start: float,
) -> AudioClipPlan:
    """
    A whole-recording clip: source range is the recording's own full
    span (segment.recording_start/recording_end), placed starting at
    `timeline_start` and running for exactly that same duration --
    source_duration and timeline_duration are equal by construction,
    never independently computed, so they can never drift apart.
    """

    source_start = segment.recording_start
    source_end = segment.recording_end
    duration = source_end - source_start

    return AudioClipPlan(
        recording_file=selection.recording_file,
        source_start=round(source_start, 3),
        source_end=round(source_end, 3),
        timeline_start=round(timeline_start, 3),
        timeline_end=round(timeline_start + duration, 3),
        source_duration=round(duration, 3),
        timeline_duration=round(duration, 3),
        segment_ids=(
            [selection.representative_segment_id]
            if selection.representative_segment_id is not None
            else []
        ),
        confidence=selection.representative_confidence,
        reason=selection.reason,
    )


def _find_overlapping_primary(
    alternate: TimelineSelection,
    primaries: list[TimelineSelection],
) -> TimelineSelection | None:
    """
    Which primary selection (word-position space) this alternate
    competed with in its Step 6 overlap cluster. Every alternate is
    guaranteed to overlap exactly one cluster's primary by
    construction (engine/editorial_timeline.py builds selections
    cluster-by-cluster), so the first word-position overlap found is
    the right one.
    """

    for primary in primaries:
        if primary.start < alternate.end and alternate.start < primary.end:
            return primary

    return None


def build_audio_clip_plans(
    editorial_timeline: EditorialTimeline,
    segments: list[TimelineSegment],
) -> TimelinePlan:
    """
    Convert every non-gap TimelineSelection into a whole-recording
    AudioClipPlan on the FINAL, real, assembled timeline.

    `segments` must be the SAME segment population (e.g.
    GlobalTimelineMap.segments) that produced `editorial_timeline` via
    Steps 5/6 -- every selection's representative_segment_id must be
    findable in it. A selection whose segment can't be found is a
    structural inconsistency (mismatched inputs passed to this
    function), so it raises immediately rather than being silently
    skipped.
    """

    segments_by_id = {segment.segment_id: segment for segment in segments}

    def _lookup_segment(selection: TimelineSelection) -> TimelineSegment:
        segment = segments_by_id.get(selection.representative_segment_id)
        if segment is None:
            raise ValueError(
                f"No TimelineSegment found for "
                f"representative_segment_id="
                f"{selection.representative_segment_id!r} "
                f"(recording_file={selection.recording_file!r}), but "
                f"the editorial timeline selected it for "
                f"[{selection.start:.3f}, {selection.end:.3f}) -- "
                f"`segments` passed here must be the SAME segment "
                f"population (or a superset) that produced this "
                f"EditorialTimeline via Steps 5/6."
            )
        return segment

    clips: list[AudioClipPlan] = []
    results: list[AudioClipPlanResult] = []

    # --------------------------------------------------
    # Pass 1: primaries, sequential concatenation
    # --------------------------------------------------

    primaries = sorted(
        (
            s for s in editorial_timeline.selections
            if s.reason in ("single_available", "primary")
        ),
        key=lambda s: s.start,
    )

    cursor = 0.0
    primary_timeline_start: dict[str, float] = {}

    for selection in primaries:

        segment = _lookup_segment(selection)
        clip = _build_clip(selection, segment, timeline_start=cursor)

        clips.append(clip)
        results.append(
            AudioClipPlanResult(
                recording_file=selection.recording_file,
                timeline_start=clip.timeline_start,
                timeline_end=clip.timeline_end,
                placement_offset=segment.recording_start,
                attempted_source_start=clip.source_start,
                attempted_source_end=clip.source_end,
                clip=clip,
                errors=[],
            )
        )

        primary_timeline_start[selection.recording_file] = clip.timeline_start
        cursor = clip.timeline_end

    # --------------------------------------------------
    # Pass 2: alternates, aligned to their primary's timeline position
    # --------------------------------------------------

    alternates = [
        s for s in editorial_timeline.selections if s.reason == "alternate"
    ]

    for selection in alternates:

        segment = _lookup_segment(selection)

        overlapping_primary = _find_overlapping_primary(selection, primaries)

        if overlapping_primary is None:
            results.append(
                AudioClipPlanResult(
                    recording_file=selection.recording_file,
                    timeline_start=selection.start,
                    timeline_end=selection.end,
                    placement_offset=segment.recording_start,
                    attempted_source_start=None,
                    attempted_source_end=None,
                    clip=None,
                    errors=[
                        f"{selection.recording_file}: no overlapping "
                        f"primary found for this alternate -- Step 6's "
                        f"overlap clustering should make this "
                        f"impossible; treat as a bug."
                    ],
                )
            )
            continue

        alternate_timeline_start = primary_timeline_start[
            overlapping_primary.recording_file
        ]

        clip = _build_clip(
            selection, segment, timeline_start=alternate_timeline_start
        )

        clips.append(clip)
        results.append(
            AudioClipPlanResult(
                recording_file=selection.recording_file,
                timeline_start=clip.timeline_start,
                timeline_end=clip.timeline_end,
                placement_offset=segment.recording_start,
                attempted_source_start=clip.source_start,
                attempted_source_end=clip.source_end,
                clip=clip,
                errors=[],
            )
        )

    return TimelinePlan(
        timeline_start=0.0,
        timeline_end=cursor,
        clips=clips,
        results=results,
    )