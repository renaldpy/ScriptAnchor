"""
Phase 7: Rebuild only the segments affected by a correction.

Given a set of affected segment ids, this reloads each segment's
original, immutable raw text -- already stored on its existing
SegmentMetadata (`segment.text`), so nothing needs to be re-read from
the raw Whisper JSON files -- reruns it through build_segment with
corrections applied, and swaps the new SegmentMetadata into place.
Every other segment is returned unchanged.
"""

from engine.segment_builder import build_segment


def rebuild_corrected_segments(
    affected_segment_ids: list[int],
    segment_metadata: list,
    database,
    corrections,
) -> list:
    """
    Returns a new segment_metadata list with `affected_segment_ids`
    rebuilt (corrections applied) and every other segment unchanged.
    Does not mutate the input list.
    """
    affected = set(affected_segment_ids)

    rebuilt = []
    for segment in segment_metadata:
        if segment.id not in affected:
            rebuilt.append(segment)
            continue

        new_segment = build_segment(
            segment_id=segment.id,
            recording_file=segment.recording_file,
            text=segment.text,  # raw transcript text -- never modified
            database=database,
            corrections=corrections,
        )
        rebuilt.append(new_segment)

    return rebuilt