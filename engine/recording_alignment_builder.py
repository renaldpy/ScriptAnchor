"""
engine/recording_alignment_builder.py

consolidate already-computed SegmentAlignment results
into one RecordingAlignment per recording.

This does NOT run any alignment itself -- no candidate generation, no
Edlib, no sentence windows, no re-verification, no assumption of
continuity. It only reads SegmentAlignment.master_start/master_end/
confidence/verified for the segments belonging to one Recording (from
Step 1's recording_loader.py) and summarizes them.
"""

from utils.models import Recording, SegmentAlignment, RecordingAlignment


def is_usable_segment_alignment(alignment: SegmentAlignment) -> bool:
    """
    A segment alignment contributes to a recording-level view only if
    it's verified AND has a coherent master range. A low-confidence or
    failed alignment must not move a recording's inferred position --
    it's excluded entirely, not down-weighted.

    Public (not underscore-prefixed) because
    engine/recording_segment_alignment_builder.py needs the exact same
    check -- kept in one place rather than letting two slightly
    different definitions of "usable" drift apart across modules.
    """
    return (
        alignment.verified
        and alignment.master_start >= 0
        and alignment.master_end >= alignment.master_start
    )


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Merge overlapping AND adjacent (zero-gap) inclusive [start, end]
    intervals. Adjacency merges too -- [631,650] and [651,670] have no
    unsupported master word between them, so they collapse into one
    [631,670] -- this matches the worked example in the spec exactly
    (verified below in testing).
    """
    if not intervals:
        return []

    ordered = sorted(intervals)
    merged = [ordered[0]]

    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]

        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged


def _check_position_order(
    recording_file: str,
    ordered_positions: list[tuple[int, int]],
) -> None:
    """
    Diagnostic only, per the spec: doesn't reject an
    out-of-order recording, it just needs to make the problem visible
    for a later step to act on. Not stored on RecordingAlignment (no
    field for it) -- surfaced as a printed warning instead, matching
    how sentence-window/recording-router issues are already surfaced
    elsewhere in this project. If next step ends up needing this
    programmatically rather than just in logs, that's a real argument
    for adding the optional `segment_ids` field the spec mentions --
    not done here since it wasn't asked for yet.

    `ordered_positions` is [(segment_id, master_start), ...] in
    recording/audio order, accepted segments only.
    """
    for (prev_id, prev_start), (next_id, next_start) in zip(
        ordered_positions, ordered_positions[1:]
    ):
        if next_start < prev_start:
            print(
                f"  *** WARNING: {recording_file}: segment {next_id} "
                f"(master_start={next_start}) comes AFTER segment {prev_id} "
                f"(master_start={prev_start}) in audio order, but maps to "
                f"an EARLIER master position -- this recording's "
                f"first_word/last_word extent may be misleading. ***"
            )


def build_recording_alignment(
    recording: Recording,
    segment_alignments: dict[int, SegmentAlignment],
) -> RecordingAlignment | None:
    """
    Consolidate a recording's already-computed segment alignments into
    one RecordingAlignment.

    Returns None if the recording has no usable (verified, coherent)
    segment alignments at all -- there's nothing to summarize.
    """

    accepted: list[SegmentAlignment] = []
    ordered_positions: list[tuple[int, int]] = []

    # recording.segments is audio/chronological order (Step 1) -- kept
    # here both for the position-order diagnostic and for
    # deterministic iteration.
    for segment in recording.segments:
        alignment = segment_alignments.get(segment.id)

        if alignment is None:
            continue

        if not is_usable_segment_alignment(alignment):
            continue

        accepted.append(alignment)
        ordered_positions.append((segment.id, alignment.master_start))

    if not accepted:
        return None

    first_word = min(a.master_start for a in accepted)
    last_word = max(a.master_end for a in accepted)

    matched_segments = len(accepted)

    confidence = sum(a.confidence for a in accepted) / matched_segments

    intervals = [(a.master_start, a.master_end) for a in accepted]
    merged = _merge_intervals(intervals)
    covered_words = sum(end - start + 1 for start, end in merged)

    extent = last_word - first_word + 1
    coverage = covered_words / extent if extent > 0 else 0.0

    _check_position_order(recording.recording_file, ordered_positions)

    return RecordingAlignment(
        recording_file=recording.recording_file,
        first_word=first_word,
        last_word=last_word,
        matched_segments=matched_segments,
        confidence=round(confidence, 4),
        coverage=round(coverage, 4),
    )


def build_all_recording_alignments(
    recordings: list[Recording],
    segment_alignments: list[SegmentAlignment],
) -> list[RecordingAlignment]:
    """
    Small convenience wrapper, not explicitly asked for by the spec
    but a natural minimal addition: build one RecordingAlignment per
    recording that has at least one usable segment alignment, from the
    flat SegmentAlignment list as it's actually stored
    (Data/segment_alignments.pkl), building the id-keyed dict
    build_recording_alignment() expects internally.

    Recordings with zero usable segment alignments are silently
    omitted (matches build_recording_alignment's own
    None-for-nothing-usable contract) -- a caller that needs to know
    which recordings produced nothing should diff the input Recording
    list's recording_files against this output's.
    """

    by_id = {sa.segment_id: sa for sa in segment_alignments}

    results = []
    for recording in recordings:
        result = build_recording_alignment(recording, by_id)
        if result is not None:
            results.append(result)

    return results