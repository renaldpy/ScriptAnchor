"""
engine/recording_timeline_layout.py

Phase 1, Step 4: place each WHOLE recording onto the master-script-
position timeline as a single block.

============================================================
REDESIGNED: segments are placement EVIDENCE only, never cut points
============================================================
Individual WhisperX segments were only ever used to establish WHERE a
recording belongs in the master script -- exactly what Step 2's
RecordingAlignment.first_word/last_word already aggregates from
segment-level matches. They are NOT independent editorial units. The
thing that actually gets placed on the timeline -- and eventually
exported -- is the WHOLE recording file, start to finish, never a
trimmed sub-range of it.

So this module places ONE synthetic "whole recording" TimelineSegment
per recording, reusing the existing TimelineSegment model exactly as
before, just now representing the FULL file instead of one WhisperX
chunk:

    recording_start = 0.0
    recording_end   = the recording's own full real duration
    timeline_start  = recording_alignment.first_word
    timeline_end    = recording_alignment.last_word

Recordings with no usable RecordingAlignment are excluded entirely --
no evidence, no placement, same "no fabrication" rule as everywhere
else in this project.

Because each recording now contributes exactly ONE TimelineSegment,
Steps 5 and 8 need NO changes at all -- they're pure interval math
over whatever segments they're given, and don't care whether a
"segment" represents one WhisperX chunk or one whole file. Step 6 and
Step 7 do change (see their own module docstrings) since trimming a
selection to a sub-range no longer makes sense once the editorial and
export unit is the whole recording.
"""

from utils.models import (
    Recording,
    RecordingAlignment,
    TimelineSegment,
    RecordingTimelineLayout,
)


def _recording_duration(recording: Recording) -> float:
    """
    The recording's own full real-world duration -- the latest known
    RecordingWord.end across every segment (a transcription-derived
    proxy for true media duration; exact physical file duration is a
    separate concern, same caveat as everywhere else in this
    project), falling back to the latest segment.end if the recording
    somehow has no timed words at all.
    """
    word_ends = [
        w.end
        for s in recording.segments
        for w in s.words
        if w.end is not None
    ]
    if word_ends:
        return max(word_ends)

    segment_ends = [s.end for s in recording.segments]
    return max(segment_ends) if segment_ends else 0.0


def _preview_text(recording: Recording, limit: int = 200) -> str:
    """
    Human-readable snippet for debug reports only -- never used for
    anything editorial. Every segment's text, joined and truncated.
    """
    full_text = " ".join(s.text for s in recording.segments if s.text)
    if len(full_text) <= limit:
        return full_text
    return full_text[:limit].rstrip() + "..."


def build_recording_timeline_layout(
    recording: Recording,
    recording_alignment: RecordingAlignment | None,
) -> RecordingTimelineLayout | None:
    """
    Place one WHOLE recording as a single block on the master-script-
    position timeline.

    Returns None if there's no usable RecordingAlignment -- nothing
    to place, not an error.
    """

    if recording_alignment is None:
        return None

    recording_duration = _recording_duration(recording)

    whole_recording_segment = TimelineSegment(
        # Representative id for provenance/debugging only -- the
        # FIRST WhisperX segment's own id (globally unique across the
        # whole Raw_Results set -- see recording_loader.py). There is
        # no single meaningful "segment_id" for a whole recording;
        # this is purely a traceability anchor, matching the same
        # "representative, not authoritative" convention already
        # established for TimelineSelection.representative_segment_id
        # in Step 6.
        segment_id=recording.segments[0].id if recording.segments else -1,
        recording_file=recording.recording_file,

        recording_start=0.0,
        recording_end=recording_duration,

        timeline_start=float(recording_alignment.first_word),
        timeline_end=float(recording_alignment.last_word),

        text=_preview_text(recording),
        speaker=None,

        master_start=recording_alignment.first_word,
        master_end=recording_alignment.last_word,

        confidence=recording_alignment.confidence,
        verified=True,
    )

    return RecordingTimelineLayout(
        recording_file=recording.recording_file,

        offset=float(recording_alignment.first_word),

        timeline_start=float(recording_alignment.first_word),
        timeline_end=float(recording_alignment.last_word),

        confidence=recording_alignment.confidence,
        coverage=recording_alignment.coverage,

        reliable=True,

        segments=[whole_recording_segment],
    )


def build_all_recording_timeline_layouts(
    recordings: list[Recording],
    recording_alignments: list[RecordingAlignment],
) -> list[RecordingTimelineLayout]:
    """
    One RecordingTimelineLayout per recording that has a usable
    RecordingAlignment, each containing exactly ONE whole-recording
    TimelineSegment (see build_recording_timeline_layout()).

    NOTE the signature change: individual SegmentAlignments are no
    longer a parameter here. Step 2's per-segment data was only ever
    needed to place individual segments, which this module no longer
    does -- RecordingAlignment (Step 2's coarse, recording-level
    summary) is the only input this stage needs now.
    """

    alignments_by_recording = {
        alignment.recording_file: alignment
        for alignment in recording_alignments
    }

    layouts = []

    for recording in recordings:

        recording_alignment = alignments_by_recording.get(
            recording.recording_file
        )

        layout = build_recording_timeline_layout(recording, recording_alignment)

        if layout is not None:
            layouts.append(layout)

    return layouts