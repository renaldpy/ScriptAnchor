"""
utils/recordings.py

Groups a flat list of SegmentMetadata by recording, preserving each
recording's segment order.

This is deliberately the smallest possible abstraction: a
dict[str, list[SegmentMetadata]], not a new dataclass. The supplied
codebase has no existing Recording-grouping object -- segments are
loaded as a flat list (see build_segment_alignment.py) that happens to
be recording-contiguous by construction (build_segment_metadata.py
processes one raw JSON file, i.e. one recording, at a time), but
nothing enforces or makes that explicit. This function makes it
explicit without assuming contiguity, so it stays correct even if a
segment_metadata.pkl is ever filtered, reordered, or partially rebuilt
"""

from collections import defaultdict

from utils.models import SegmentMetadata


def group_segments_by_recording(
    segments: list[SegmentMetadata],
) -> dict[str, list[SegmentMetadata]]:
    """
    Returns {recording_file: [segments in original list order]}.

    Order within each recording is whatever order the segments
    appeared in the input list (which, for the existing pipeline, is
    WhisperX's own chronological order within that recording -- see
    build_segment_metadata.py). This function does not re-sort by any
    other key (e.g. timestamps), since SegmentMetadata doesn't
    currently carry timestamp fields to sort by.
    """

    grouped: dict[str, list[SegmentMetadata]] = defaultdict(list)

    for segment in segments:
        grouped[segment.recording_file].append(segment)

    return dict(grouped)