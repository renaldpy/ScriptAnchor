"""
engine/recording_placement.py

determine one global timeline placement
for an entire physical recording, using WORD-LEVEL timing anchors
derived from existing alignment traceback

never cutting the recording into its Whisper segments and placing those independently,
and never using a segment's *start* time as a stand-in for where its
matched word actually occurs.

    A matched word provides timing evidence; a matched segment
    provides alignment evidence; neither a WhisperX segment boundary
    nor RecordingAlignment.first_word should be treated as the
    physical timestamp of the matched content.

    NOTE ON A REVERTED EXPERIMENT: a prior version of
    build_recording_placement() replaced the real anchor-weighted
    offset below with `final_offset = float(recording_alignment.first_word)`
    -- i.e. "master word index N" treated directly as "timeline second
    N", with `reliable` hardcoded to True regardless of evidence. That
    was a fake-timing shortcut of exactly the kind this whole module
    exists to refuse (see engine/master_timing.py's docstring): a
    recording placed this way has NO relationship to when its content
    actually occurs in real audio time, only to which master word it
    starts near, under a uniform "1 word = 1 second" assumption no
    real narration follows. It very likely got introduced because
    MasterTimeline.time_for_word() was returning None almost
    everywhere (a canonical_mapping bug in
    utils/canonical_pipeline.py's contraction handling was silently
    corrupting master-word timing from partway through the narration
    onward), which made `anchors` empty for most/every recording and
    tripped the ORIGINAL "return None -- nothing to place" path below
    for all of them. That's a real upstream bug to fix at its source,
    not a reason to bypass word-level evidence here. Once the
    canonicalization bug is fixed, real anchors should become
    available again and this module should need no shortcut.


build_recording_placement()
now takes the raw Recording + SegmentAlignment + Alignment +
SegmentMetadata dicts directly, rather than a pre-built
RecordingAlignmentView

this step now performs its own three-way join
by segment_id (Recording <-> SegmentMetadata <-> Alignment/
SegmentAlignment), per the spec's explicit instruction not to assume
list position is the join key. RecordingAlignmentView 

============================================================
DECISION TO CHANGE / FLAG: canonical_mapping -> RecordingWord is not
a guaranteed-safe direct index join
============================================================
This assumes:

    raw_index = segment_metadata.canonical_mapping[traceback_step.segment_index]
    recording_word = recording_segment.words[raw_index]

This assumes SegmentMetadata.words and RecordingSegment.words are the
SAME list, positionally. They are not, 

structurally: SegmentMetadata.words
is built by tokenizing segment["text"] through the canonicalization
pipeline (text-derived), while RecordingSegment.words is WhisperX's own
raw word-timestamp array (see engine/recording_loader.py) -- and
recording_loader.py used to additionally DROP any word missing a
start/end timestamp (a real, documented WhisperX quirk), which shifted
every later index in RecordingSegment.words relative to whatever
canonical_mapping assumes it's indexing into. A silent index
misalignment here wouldn't crash -- it would produce a wrong but
plausible-looking timestamp, which is worse than the segment-start
imprecision this correction exists to fix.

FIXED (see recording_loader.py): dropped words are now kept as
untimed placeholders (start=None, end=None) at their original index
instead of being removed, so RecordingSegment.words stays positionally
aligned with what canonical_mapping assumes. This module's job in
that fix is the other half: _collect_word_level_anchors() now
explicitly skips any RecordingWord with start/end None, since a word
with no timestamp obviously can't serve as timing evidence -- same
"skip and count, never fabricate" philosophy as everything else here.

Mitigation implemented: before trusting a mapped RecordingWord as an
anchor, `_words_plausibly_match()` does a loose content check between
the traceback's own `segment_word` string (what the alignment actually
matched) and the mapped RecordingWord.word. If they don't plausibly
match, that specific anchor is skipped (counted, not silently dropped)
rather than trusted. This is a sanity gate, not a second alignment
system -- no search, no edit distance, just "is this obviously the
same word." If this rejects anchors more than rarely in practice, that
is itself useful diagnostic signal that SegmentMetadata.words and
RecordingSegment.words have drifted apart for that segment, worth
investigating directly rather than just trusting the mitigation
forever.
"""

import re
import statistics as _statistics

from utils.models import (
    Recording,
    RecordingWord,
    SegmentAlignment,
    SegmentMetadata,
    Alignment,
    RecordingAlignment,
    RecordingPlacement,
)

from engine.master_timing import MasterTimeline
from engine.recording_alignment_builder import is_usable_segment_alignment


OUTLIER_MAD_THRESHOLD = 3.0
RELIABLE_INLIER_FRACTION = 0.5


class Anchor:
    """One piece of placement evidence: a single matched WORD's
    implied global offset (not a whole segment's, per the correction
    above)."""

    __slots__ = (
        "segment_id",
        "recording_word_index",
        "recording_time",
        "master_word",
        "master_time",
        "implied_offset",
        "weight",
    )

    def __init__(self, segment_id, recording_word_index, recording_time,
                 master_word, master_time, weight):
        self.segment_id = segment_id
        self.recording_word_index = recording_word_index
        self.recording_time = recording_time
        self.master_word = master_word
        self.master_time = master_time
        self.implied_offset = master_time - recording_time
        self.weight = weight


def _normalize_for_comparison(word: str) -> str:
    """Loose normalization for the anchor safety check only -- strip
    surrounding punctuation, lowercase. Not a canonicalization
    reimplementation; just enough to tell 'Microsoft,' and 'microsoft'
    apart from a genuinely different word."""
    return re.sub(r"^\W+|\W+$", "", str(word).lower())


def _words_plausibly_match(canonical_word, recording_word: str) -> bool:
    a = _normalize_for_comparison(canonical_word)
    b = _normalize_for_comparison(recording_word)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _collect_word_level_anchors(
    recording: Recording,
    segment_alignments: dict[int, SegmentAlignment],
    alignments: dict[int, Alignment],
    segment_metadata: dict[int, SegmentMetadata],
    timeline: MasterTimeline,
) -> tuple[list[Anchor], int]:
    """
    One anchor per usable MATCH/SUBSTITUTE traceback step across every
    usable segment in this recording, in audio order.

    Returns (anchors, skipped_misaligned_count) -- the second value is
    purely diagnostic (see module docstring's mitigation note).
    """

    anchors: list[Anchor] = []
    skipped_misaligned = 0

    for recording_segment in recording.segments:  # audio order
        segment_id = recording_segment.id

        segment_alignment = segment_alignments.get(segment_id)
        if segment_alignment is None or not is_usable_segment_alignment(segment_alignment):
            continue

        alignment = alignments.get(segment_id)
        if alignment is None:
            continue

        meta = segment_metadata.get(segment_id)
        if meta is None:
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

            # recording_loader.py keeps untimed words as placeholders
            # (start=None, end=None) instead of dropping them, so
            # indices stay stable -- but that means we must explicitly
            # reject them here rather than assume every entry in
            # recording_segment.words has real timing. A word with no
            # timestamp is exactly the "no evidence" case this whole
            # module is built to skip, not fabricate.
            if recording_word.start is None or recording_word.end is None:
                skipped_misaligned += 1
                continue

            if not _words_plausibly_match(step.segment_word, recording_word.word):
                skipped_misaligned += 1
                continue

            master_time = timeline.time_for_word(step.master_index)
            if master_time is None:
                continue

            anchors.append(
                Anchor(
                    segment_id=segment_id,
                    recording_word_index=raw_index,
                    recording_time=recording_word.start,
                    master_word=step.master_index,
                    master_time=master_time,
                    weight=segment_alignment.confidence,
                )
            )

    return anchors, skipped_misaligned


def _reject_outliers(anchors: list[Anchor]) -> list[Anchor]:
    """
    median-absolute-deviation based rejection,
    kept deliberately simple.
    """

    if len(anchors) < 3:
        return list(anchors)

    offsets = [a.implied_offset for a in anchors]
    median = _statistics.median(offsets)
    deviations = [abs(o - median) for o in offsets]
    mad = _statistics.median(deviations)

    if mad == 0:
        inliers = [a for a, d in zip(anchors, deviations) if d == 0]
    else:
        inliers = [
            a for a, d in zip(anchors, deviations)
            if d <= OUTLIER_MAD_THRESHOLD * mad
        ]

    return inliers if inliers else list(anchors)


def _recording_duration(recording: Recording) -> float:
    """
    Prefers the latest known RecordingWord.end across every segment
    falls back to segment.end if a
    recording somehow has no words at all.

    Placeholder words can have end=None, so those are excluded from
    this max() -- a None value would either crash the comparison or
    (worse, if it happened to compare as "less than" every float)
    silently produce a too-short duration.
    """
    word_ends = [
        w.end for s in recording.segments for w in s.words
        if w.end is not None
    ]
    if word_ends:
        return max(word_ends)

    segment_ends = [s.end for s in recording.segments]
    return max(segment_ends) if segment_ends else 0.0


def build_recording_placement(
    recording: Recording,
    recording_alignment: RecordingAlignment | None,
    segment_alignments: dict[int, SegmentAlignment],
    alignments: dict[int, Alignment],
    segment_metadata: dict[int, SegmentMetadata],
    timeline: MasterTimeline,
) -> RecordingPlacement | None:
    """
    Determine one global timeline placement for a recording, from
    word-level timing anchors.

    `recording_alignment` is Step 2's coarse summary (engine/
    recording_alignment_builder.py) -- reused directly for
    master_first_word/master_last_word/confidence/coverage/
    matched_segments on the output, not recomputed here.

    Returns None if there's no usable RecordingAlignment, or if no
    word-level anchor has known master timing (Option B narration
    coverage gap) -- both real "nothing to place" cases, not errors.
    A recording legitimately returning None here means it cannot be
    placed on the timeline YET -- that's real information for the
    caller (see build_all_recording_timeline_layouts(), which skips
    it), not something to paper over with a guessed position.
    """

    if recording_alignment is None:
        return None

    anchors, _skipped = _collect_word_level_anchors(
        recording, segment_alignments, alignments, segment_metadata, timeline,
    )
    if not anchors:
        return None

    inliers = _reject_outliers(anchors)

    total_weight = sum(a.weight for a in inliers)
    if total_weight > 0:
        final_offset = sum(a.implied_offset * a.weight for a in inliers) / total_weight
    else:
        final_offset = _statistics.mean(a.implied_offset for a in inliers)

    reliable = (len(inliers) / len(anchors)) >= RELIABLE_INLIER_FRACTION

    recording_duration = _recording_duration(recording)

    return RecordingPlacement(
        recording_file=recording.recording_file,
        master_first_word=recording_alignment.first_word,
        master_last_word=recording_alignment.last_word,
        timeline_start=round(final_offset, 3),
        timeline_end=round(final_offset + recording_duration, 3),
        confidence=recording_alignment.confidence,
        coverage=recording_alignment.coverage,
        matched_segments=recording_alignment.matched_segments,
        anchor_count=len(inliers),
        reliable=reliable,
    )


def build_recording_placement_with_diagnostics(
    recording: Recording,
    recording_alignment: RecordingAlignment | None,
    segment_alignments: dict[int, SegmentAlignment],
    alignments: dict[int, Alignment],
    segment_metadata: dict[int, SegmentMetadata],
    timeline: MasterTimeline,
):
    """
    Same as build_recording_placement(), but also returns the full
    anchor list (before/after outlier rejection) and the count of
    anchors skipped by the word-match safety check, for the debug CLI.

    Returns (placement | None, all_anchors, inlier_anchors, skipped_misaligned_count).
    """

    if recording_alignment is None:
        return None, [], [], 0

    anchors, skipped_misaligned = _collect_word_level_anchors(
        recording, segment_alignments, alignments, segment_metadata, timeline,
    )
    if not anchors:
        return None, [], [], skipped_misaligned

    inliers = _reject_outliers(anchors)
    placement = build_recording_placement(
        recording, recording_alignment, segment_alignments, alignments, segment_metadata, timeline,
    )

    return placement, anchors, inliers, skipped_misaligned