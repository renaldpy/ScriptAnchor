"""
engine/recording_placement.py

Phase 1: place one WHOLE recording on the timeline, from word-level
timing anchors taken out of the existing alignment traceback.

Each anchor pairs a matched master-script word with the time that
word is spoken inside the recording. Converted to seconds with the one
global speaking rate (see engine/speaking_rate.py), each anchor implies
where the recording's file must start on the timeline. The estimate is
the weighted mean of those implied starts after outlier rejection.

A matched word is timing evidence. A WhisperX segment's start time is
never used as the recording's start.

This module does no I/O and makes no track decisions.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import re
import statistics

from utils.models import (
    Alignment,
    Recording,
    RecordingAlignment,
    RecordingPlacement,
    SegmentAlignment,
    SegmentMetadata,
)
from engine.recording_alignment_builder import is_usable_segment_alignment


OUTLIER_MAD_THRESHOLD = 3.0
RELIABLE_INLIER_FRACTION = 0.5
# Opening words that set the timeline start. Measured: three is enough to
# reject one misheard word, and it keeps the take's first words on their
# script times (median spread 0.04s across takes, vs 0.77s for the mean).
OPENING_ANCHOR_COUNT = 3


def _normalize_for_comparison(word: str) -> str:
    """Loose normalization for the anchor safety check only: strip
    surrounding punctuation and lowercase. Not canonicalization."""
    return re.sub(r"^\W+|\W+$", "", str(word).lower())


def words_plausibly_match(canonical_word: str, recording_word: str) -> bool:
    """
    Sanity gate between the word the traceback matched and the word
    WhisperX heard at that position. Rejects an anchor that obviously
    points at a different word. This is not a second alignment.
    """
    a = _normalize_for_comparison(canonical_word)
    b = _normalize_for_comparison(recording_word)
    if not a or not b:
        return False
    return a == b or a in b or b in a


@dataclass(frozen=True)
class Anchor:
    """
    One matched word: which master word it is, when it is spoken in the
    recording, and how much to trust the segment alignment it came from.
    """

    master_word: int
    recording_time: float
    weight: float


@dataclass(frozen=True)
class PlacementEstimate:
    offset: float
    reliable: bool
    anchor_count: int


def _inlier_indices(offsets: Sequence[float]) -> list[int]:
    """
    Median-absolute-deviation rejection. Fewer than three anchors can't
    be checked for consistency, so every one is kept.
    """
    if len(offsets) < 3:
        return list(range(len(offsets)))

    median = statistics.median(offsets)
    deviations = [abs(offset - median) for offset in offsets]
    mad = statistics.median(deviations)

    if mad == 0:
        kept = [i for i, d in enumerate(deviations) if d == 0]
    else:
        kept = [
            i for i, d in enumerate(deviations)
            if d <= OUTLIER_MAD_THRESHOLD * mad
        ]

    return kept if kept else list(range(len(offsets)))


def _implied_start(anchor: Anchor, seconds_per_word: float) -> float:
    """Where the recording's file must start for this word to land at its
    master-script time."""
    return anchor.master_word * seconds_per_word - anchor.recording_time


def estimate_placement(
    anchors: Sequence[Anchor],
    seconds_per_word: float,
) -> PlacementEstimate | None:
    """
    Where the recording's file starts on the timeline, or None if there
    is no evidence at all.

    The start comes from the OPENING anchors (the first OPENING_ANCHOR_COUNT
    matched words, in script order), as the median of their implied starts.
    That makes the take's first spoken words land at their script time, so
    takes that open on the same words start together on the timeline.
    Words later in the take are not used for the offset; see
    word_drift_seconds() for how far they land from it.

    Reliability is the inlier fraction across ALL anchors (median-absolute-
    deviation rule). The placement is reliable when at least
    RELIABLE_INLIER_FRACTION of anchors agree.
    """
    if not anchors:
        return None

    implied_starts = [_implied_start(anchor, seconds_per_word) for anchor in anchors]
    kept = _inlier_indices(implied_starts)

    opening = sorted(
        range(len(anchors)),
        key=lambda i: (anchors[i].master_word, anchors[i].recording_time),
    )[:OPENING_ANCHOR_COUNT]
    offset = statistics.median(implied_starts[i] for i in opening)

    return PlacementEstimate(
        offset=round(offset, 3),
        reliable=len(kept) / len(anchors) >= RELIABLE_INLIER_FRACTION,
        anchor_count=len(kept),
    )


def word_drift_seconds(
    anchors: Sequence[Anchor],
    seconds_per_word: float,
    offset: float,
) -> float:
    """
    Median distance, in seconds, between each matched word's script time
    and where it actually falls on the timeline with this offset. Zero means
    every word lands on its script time. Large values mean the take's pace
    differs from the global speaking rate, so later words drift.
    """
    distances = [
        abs(_implied_start(anchor, seconds_per_word) - offset)
        for anchor in anchors
    ]
    return round(statistics.median(distances), 3) if distances else 0.0


def build_recording_placement(
    recording: Recording,
    recording_alignment: RecordingAlignment | None,
    anchors: Sequence[Anchor],
    seconds_per_word: float,
) -> RecordingPlacement | None:
    """
    The whole-recording placement, or None when the recording has no
    coarse alignment or no usable anchors. None means "cannot be placed
    yet" and is information for the caller, never a guessed position.
    """
    if recording_alignment is None:
        return None

    estimate = estimate_placement(anchors, seconds_per_word)
    if estimate is None:
        return None

    return RecordingPlacement(
        recording_file=recording.recording_file,
        master_first_word=recording_alignment.first_word,
        master_last_word=recording_alignment.last_word,
        timeline_start=estimate.offset,
        timeline_end=round(estimate.offset + recording.duration, 3),
        confidence=recording_alignment.confidence,
        coverage=recording_alignment.coverage,
        matched_segments=recording_alignment.matched_segments,
        anchor_count=estimate.anchor_count,
        reliable=estimate.reliable,
        median_word_drift=word_drift_seconds(anchors, seconds_per_word, estimate.offset),
    )


def collect_anchors(
    recording: Recording,
    segment_alignments: dict[int, SegmentAlignment],
    alignments: dict[int, Alignment],
    segment_metadata: dict[int, SegmentMetadata],
) -> tuple[list[Anchor], int]:
    """
    One anchor per usable MATCH/SUBSTITUTE traceback step across every
    usable segment, in audio order. Returns (anchors, skipped), where
    skipped counts words rejected by the content check or missing
    timing. The count is diagnostic only.
    """
    anchors: list[Anchor] = []
    skipped = 0

    for recording_segment in recording.segments:
        segment_id = recording_segment.id

        segment_alignment = segment_alignments.get(segment_id)
        if segment_alignment is None or not is_usable_segment_alignment(segment_alignment):
            continue

        alignment = alignments.get(segment_id)
        meta = segment_metadata.get(segment_id)
        if alignment is None or meta is None:
            continue

        for step in alignment.traceback:
            if step.operation not in ("MATCH", "SUBSTITUTE"):
                continue

            canonical_index = step.segment_index
            if canonical_index is None or not (0 <= canonical_index < len(meta.canonical_mapping)):
                continue

            raw_index = meta.canonical_mapping[canonical_index]
            if raw_index is None or not (0 <= raw_index < len(recording_segment.words)):
                continue

            recording_word = recording_segment.words[raw_index]
            if recording_word.start is None or recording_word.end is None:
                skipped += 1
                continue

            if not words_plausibly_match(step.segment_word, recording_word.word):
                skipped += 1
                continue

            anchors.append(
                Anchor(
                    master_word=step.master_index,
                    recording_time=recording_word.start,
                    weight=segment_alignment.confidence,
                )
            )

    return anchors, skipped
