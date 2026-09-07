"""
engine/recording_segment_alignment_builder.py

Builds a RecordingAlignmentView: for one recording, the bridge between
source-audio timing (RecordingSegment/RecordingWord) and
already-computed master-script positions (SegmentAlignment) --
preserving audio/chronological order and keeping unmatched segments
visible (not dropped), so a later phase can see exactly where in the
source audio a gap in master-script coverage falls.

Does NOT run any alignment: no candidate generation, no Edlib, no
sentence windows, no re-verification, no re-canonicalization.
"""

from utils.models import (
    Recording,
    SegmentAlignment,
    MasterDatabase,
    RecordingAlignment,
    RecordingSegmentAlignment,
    RecordingAlignmentView,
)

from engine.recording_alignment_builder import (
    build_recording_alignment,
    is_usable_segment_alignment,
)


def _covered_sentence_ids(
    database: MasterDatabase | None,
    master_start: int | None,
    master_end: int | None,
) -> list[int]:
    """
    Distinct sentence ids overlapped by [master_start, master_end]
    (inclusive), in order of first appearance. Empty if there's no
    master range (unmatched segment) or no database was supplied --
    this is explicitly optional per the spec, not required for the
    rest of the view to be useful.
    """

    if database is None or master_start is None or master_end is None:
        return []

    sentence_ids = []
    seen = set()

    total_master_words = len(database.master_sentence_ids)

    for position in range(master_start, master_end + 1):
        if position < 0 or position >= total_master_words:
            continue

        sentence_id = database.master_sentence_ids[position]

        if sentence_id not in seen:
            seen.add(sentence_id)
            sentence_ids.append(sentence_id)

    return sentence_ids


def build_recording_alignment_view(
    recording: Recording,
    segment_alignments: dict[int, SegmentAlignment],
    database: MasterDatabase | None = None,
) -> RecordingAlignmentView:
    """
    Build the full per-segment view for one recording.

    Unlike build_recording_alignment() (which returns None for a
    recording with zero usable segment alignments), this ALWAYS
    returns a real RecordingAlignmentView -- with
    recording_alignment=None and every segment unmatched, if that's
    genuinely the case. Per Section 20 of the spec: a fully-unmatched
    recording is exactly the kind of thing a later phase needs to see,
    not have silently omitted.

    Segments are listed in `recording.segments` order (audio/
    chronological order) -- never reordered by master_start, per
    Section 6. This is deliberate even though it means the master
    positions in the output list may not be monotonically increasing;
    that's real information (see is_usable_segment_alignment's
    out-of-order warning in build_recording_alignment, which still
    fires here since this calls that function internally), not a bug
    to hide by sorting it away.

    `database` is optional -- omit it to skip attaching
    covered_sentence_ids (every segment gets an empty list instead of
    an error).
    """

    recording_alignment: RecordingAlignment | None = build_recording_alignment(
        recording, segment_alignments,
    )

    segments: list[RecordingSegmentAlignment] = []

    for segment in recording.segments:
        alignment = segment_alignments.get(segment.id)

        if alignment is not None and is_usable_segment_alignment(alignment):
            master_start = alignment.master_start
            master_end = alignment.master_end
            confidence = alignment.confidence
            verified = True
            word_count = alignment.word_count
        else:
            master_start = None
            master_end = None
            confidence = None
            verified = False
            # No SegmentAlignment to take a canonical word count from
            # -- fall back to the raw WhisperX word-timestamp count
            # from Step 1 (see the field's docstring in models.py).
            word_count = len(segment.words)

        segments.append(
            RecordingSegmentAlignment(
                segment_id=segment.id,
                recording_file=recording.recording_file,
                recording_start=segment.start,
                recording_end=segment.end,
                master_start=master_start,
                master_end=master_end,
                confidence=confidence,
                verified=verified,
                word_count=word_count,
                covered_sentence_ids=_covered_sentence_ids(
                    database, master_start, master_end,
                ),
            )
        )

    return RecordingAlignmentView(
        recording_file=recording.recording_file,
        recording_alignment=recording_alignment,
        segments=segments,
    )


def build_all_recording_alignment_views(
    recordings: list[Recording],
    segment_alignments: list[SegmentAlignment],
    database: MasterDatabase | None = None,
) -> list[RecordingAlignmentView]:
    """
    One RecordingAlignmentView per recording, unconditionally -- every
    recording produces an entry, even one with zero usable segments
    (unlike build_all_recording_alignments(), which silently omits
    those). This is the deliberate difference between the two output
    artifacts: the coarse summary list can skip empty recordings, but
    the detailed view must not, per Section 20.
    """

    by_id = {sa.segment_id: sa for sa in segment_alignments}

    return [
        build_recording_alignment_view(recording, by_id, database)
        for recording in recordings
    ]