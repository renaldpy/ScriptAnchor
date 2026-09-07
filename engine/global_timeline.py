"""
engine/global_timeline.py

Phase 1, Step 5: Global Timeline Analysis.

Once every recording has a RecordingTimelineLayout (Step 4), this
module answers one question:

    When all recordings are placed onto the same master timeline,
    what regions are covered, missing, overlapping, or duplicated?

This is pure timeline geometry over already-placed material. It does
NOT choose tracks, resolve duplicates, cut audio, or touch:

    MasterDatabase
    MasterTimeline
    Edlib
    WhisperX
    audio files
    candidate generation
    SegmentAlignment

Those have already done their jobs by the time layouts exist. Step 6
is where the editorial decisions happen -- this step only observes
and describes.

INPUT
    list[RecordingTimelineLayout]

OUTPUT
    GlobalTimelineMap
"""

from utils.models import (
    RecordingTimelineLayout,
    TimelineSegment,
    TimelineCoverageInterval,
    TimelineGap,
    TimelineConflict,
    GlobalTimelineMap,
)


# Sweep-event ordering: at an identical timestamp, an END must be
# processed before a START. Otherwise a segment that ends exactly
# where the next one begins would look like a one-instant overlap
# and produce a spurious zero-duration conflict. Sorting tuples
# ascending means the smaller value goes first, so END < START.
_EVENT_END = 0
_EVENT_START = 1


# --------------------------------------------------
# Step 5A -- flatten
# --------------------------------------------------

def _collect_segments(
    layouts: list[RecordingTimelineLayout],
) -> list[TimelineSegment]:
    """
    Flatten every TimelineSegment across every recording's layout
    into one list, sorted chronologically. Deterministic tie-breaking
    (recording_file, then segment_id) so repeated runs over the same
    input produce byte-identical output.
    """

    segments: list[TimelineSegment] = []

    for layout in layouts:
        segments.extend(layout.segments)

    segments.sort(
        key=lambda segment: (
            segment.timeline_start,
            segment.timeline_end,
            segment.recording_file,
            segment.segment_id,
        )
    )

    return segments


# --------------------------------------------------
# Step 5C -- coverage
# --------------------------------------------------

def _build_coverage_intervals(
    segments: list[TimelineSegment],
) -> list[TimelineCoverageInterval]:
    """
    Merge every segment's [timeline_start, timeline_end) into the
    smallest set of intervals such that at least one recording has
    material everywhere inside each interval.

    Only overlapping or EXACTLY adjacent (next.start <= current.end)
    intervals merge. Two intervals that are merely close together but
    not touching remain separate -- no implicit tolerance is
    introduced here; that would need to be a deliberate, configurable
    decision later, not a default.

    `segments` need not be pre-sorted by the caller; this re-sorts by
    timeline_start defensively since the merge sweep depends on it.
    """

    if not segments:
        return []

    ordered = sorted(
        segments,
        key=lambda segment: (segment.timeline_start, segment.timeline_end),
    )

    intervals: list[TimelineCoverageInterval] = []

    current_start = ordered[0].timeline_start
    current_end = ordered[0].timeline_end
    current_segment_ids = [ordered[0].segment_id]
    current_recording_files = [ordered[0].recording_file]

    for segment in ordered[1:]:

        if segment.timeline_start <= current_end:
            # Overlapping or exactly adjacent -- extend the current
            # interval rather than starting a new one.
            current_end = max(current_end, segment.timeline_end)
            current_segment_ids.append(segment.segment_id)

            if segment.recording_file not in current_recording_files:
                current_recording_files.append(segment.recording_file)

        else:
            intervals.append(
                TimelineCoverageInterval(
                    start=current_start,
                    end=current_end,
                    segment_ids=current_segment_ids,
                    recording_files=current_recording_files,
                )
            )

            current_start = segment.timeline_start
            current_end = segment.timeline_end
            current_segment_ids = [segment.segment_id]
            current_recording_files = [segment.recording_file]

    intervals.append(
        TimelineCoverageInterval(
            start=current_start,
            end=current_end,
            segment_ids=current_segment_ids,
            recording_files=current_recording_files,
        )
    )

    return intervals


# --------------------------------------------------
# Step 5D -- gaps
# --------------------------------------------------

def _build_gaps(
    timeline_start: float,
    timeline_end: float,
    coverage: list[TimelineCoverageInterval],
) -> list[TimelineGap]:
    """
    Gaps between consecutive coverage intervals only.

    `timeline_start` / `timeline_end` are accepted (matching the
    overall map's extent) but deliberately NOT used to manufacture a
    leading gap before the first interval or a trailing gap after the
    last one. We don't yet know whether the master narration begins
    at timeline zero, or where it truly ends -- the earliest/latest
    placed material is not evidence of a hole outside itself. Only
    report gaps genuinely bracketed by known coverage on both sides.
    """

    gaps: list[TimelineGap] = []

    for previous, following in zip(coverage, coverage[1:]):

        if following.start > previous.end:
            gaps.append(
                TimelineGap(
                    start=previous.end,
                    end=following.start,
                    duration=round(following.start - previous.end, 3),
                )
            )

    return gaps


# --------------------------------------------------
# Step 5E -- conflicts (sweep line)
# --------------------------------------------------

def _sweep_conflicts(
    segments: list[TimelineSegment],
) -> list[TimelineConflict]:
    """
    Sweep-line detection of regions where two or more DIFFERENT
    recordings have material active at the same time. O(n log n)
    instead of the O(n^2) all-pairs comparison, so this stays cheap
    even with hundreds or thousands of segments.

    Two overlapping segments from the SAME recording are not a
    conflict (see recording_alignment_builder.py's identical
    same-recording distinction) -- only distinct recording_files
    count, which is why `active` is keyed by segment_id (so repeated
    segments never clobber each other) while the conflict test looks
    at the set of recording_files those active segments belong to.
    """

    if not segments:
        return []

    events = []

    for segment in segments:
        events.append((segment.timeline_start, _EVENT_START, segment))
        events.append((segment.timeline_end, _EVENT_END, segment))

    events.sort(key=lambda event: (event[0], event[1]))

    active: dict[int, TimelineSegment] = {}
    conflicts: list[TimelineConflict] = []

    previous_time: float | None = None

    for time, kind, segment in events:

        # Emit a conflict for the interval [previous_time, time) using
        # whatever was active BEFORE this event is applied -- that's
        # the state that was actually in effect during that interval.
        if previous_time is not None and time > previous_time and active:

            active_recording_files = sorted(
                {s.recording_file for s in active.values()}
            )

            if len(active_recording_files) >= 2:
                conflicts.append(
                    TimelineConflict(
                        start=previous_time,
                        end=time,
                        duration=round(time - previous_time, 3),
                        segment_ids=sorted(
                            s.segment_id for s in active.values()
                        ),
                        recording_files=active_recording_files,
                    )
                )

        if kind == _EVENT_START:
            active[segment.segment_id] = segment
        else:
            active.pop(segment.segment_id, None)

        previous_time = time

    return conflicts


# --------------------------------------------------
# Public entry point
# --------------------------------------------------

def build_global_timeline(
    layouts: list[RecordingTimelineLayout],
) -> GlobalTimelineMap:
    """
    Build the complete GlobalTimelineMap for a set of already-placed
    recordings.

    Per Step 5B's decision, this uses ALL projected segments from
    every layout -- including segments whose individual alignment
    failed (verified=False) -- because the recording as a whole was
    already placed as one physical object in Step 3; an unverified
    segment doesn't lose its position, it's just weaker evidence.
    Each segment's verified/confidence metadata rides along on the
    TimelineSegment objects themselves for Step 6 to weigh later.

    Returns an empty-but-valid GlobalTimelineMap (0.0/0.0 extent, no
    segments/coverage/gaps/conflicts) if `layouts` contains no
    segments at all.
    """

    segments = _collect_segments(layouts)

    if not segments:
        return GlobalTimelineMap(
            timeline_start=0.0,
            timeline_end=0.0,
            segments=[],
            coverage=[],
            gaps=[],
            conflicts=[],
        )

    timeline_start = min(segment.timeline_start for segment in segments)
    timeline_end = max(segment.timeline_end for segment in segments)

    coverage = _build_coverage_intervals(segments)
    gaps = _build_gaps(timeline_start, timeline_end, coverage)
    conflicts = _sweep_conflicts(segments)

    return GlobalTimelineMap(
        timeline_start=timeline_start,
        timeline_end=timeline_end,
        segments=segments,
        coverage=coverage,
        gaps=gaps,
        conflicts=conflicts,
    )