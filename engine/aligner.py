"""
engine/aligner.py
"""

from utils.models import (
    SegmentAlignment,
    SegmentMetadata,
    MasterDatabase,
    Alignment,
    RecordingAlignment,
)

from engine.candidate_generator import generate_candidates
from engine.verifier import verify_candidates
from engine.long_segment_verifier import verify_long_segment_candidates
from engine.boundry_refinment import refine_boundary
from engine.repair import attempt_alignment_repair

SHORT_RECORDING_MAX_WORDS = 12


def is_short_recording(recording_canonical_words: list[str]) -> bool:
    """
    Decide whether a RECORDING (not a Whisper segment) is short enough
    to use sentence-window alignment as one unit.

    Takes the recording's aggregated canonical words directly (not a
    segment, not a list of segments) -- this keeps the classifier's
    contract unambiguous: it cannot accidentally be called with a
    single segment's words by mistake, because a segment's
    canonical_words and a recording's aggregated canonical_words are
    the same *type* (list[str]), which is exactly the kind of
    ambiguity that caused the original bug. Callers are responsible
    for aggregating first (see build_aggregate_segment).
    """

    return len(recording_canonical_words) <= SHORT_RECORDING_MAX_WORDS


def build_aggregate_segment(
    segments: list[SegmentMetadata],
) -> SegmentMetadata:
    """
    Synthesize one SegmentMetadata representing an entire recording,
    by concatenating its constituent Whisper segments' words in order.

    This is what lets the existing short-path machinery
    (generate_candidates / verify_candidates, both UNCHANGED) run
    against the whole recording's word sequence without any
    modification: a SegmentMetadata is already just "an id + ordered
    canonical_words/word_ids/...", and an aggregated recording is
    structurally identical, just assembled from several real segments
    instead of being one.

    `id` is set to the first constituent segment's id -- used only as
    a label for logging/scoring bookkeeping downstream (e.g.
    Candidate/Evidence objects reference it). The Alignment this
    produces represents the WHOLE recording; callers must not treat
    this synthetic id as a real segment id when writing per-segment
    output (see align_short_recording, which fans the result back out
    across every real segment's own id).
    """

    canonical_words: list[str] = []
    word_ids: list[int] = []
    unknown_words: list[str] = []
    words: list[str] = []
    canonical_mapping: list[int] = []
    text_parts: list[str] = []

    for segment in segments:
        canonical_words.extend(segment.canonical_words)
        word_ids.extend(segment.word_ids)
        unknown_words.extend(segment.unknown_words)
        words.extend(segment.words)
        canonical_mapping.extend(segment.canonical_mapping)
        text_parts.append(segment.text)

    return SegmentMetadata(
        id=segments[0].id,
        recording_file=segments[0].recording_file,
        text=" ".join(text_parts),
        words=words,
        canonical_words=canonical_words,
        canonical_mapping=canonical_mapping,
        word_ids=word_ids,
        unknown_words=unknown_words,
    )


def align_long_segment(
    segment: SegmentMetadata,
    database: MasterDatabase,
    top_k: int = 10,
) -> tuple[Alignment, SegmentAlignment] | None:
    """
    Verifies ONE real Whisper segment 
    via the contiguous-window strategy. Still per-segment
    since by the time this is
    called the RECORDING has already been classified as long by
    align_recording(); this function itself makes no classification
    decision.
    """

    candidates = generate_candidates(
        segment,
        database,
        top_k=top_k,
    )

    if not candidates:
        return None

    verify_result = verify_long_segment_candidates(
        segment,
        candidates,
        database,
    )

    if verify_result is None or verify_result[0] is None:
        return None

    alignment, alternative_confidences = verify_result

    return _finalize_segment_alignment(
        segment, alignment, candidates, alternative_confidences, database,
    )


def _finalize_segment_alignment(
    segment: SegmentMetadata,
    alignment: Alignment,
    candidates: list,
    alternative_confidences: list[float],
    database: MasterDatabase,
) -> tuple[Alignment, SegmentAlignment]:
    """
    Shared tail: boundary refinement + SegmentAlignment construction.
    """

    master_start, master_end = refine_boundary(
        alignment,
        segment,
        database,
    )

    

    segment_alignment = SegmentAlignment(
        segment_id=segment.id,
        recording_file=segment.recording_file,
        master_start=master_start,
        master_end=master_end,
        word_count=len(segment.word_ids),
        confidence=alignment.similarity,
        candidate_count=len(candidates),
        verified=True,
        best_candidate=0,
        top_candidates=candidates,
        alternative_alignments=alternative_confidences,
    )

    return alignment, segment_alignment


def align_short_recording(
    recording_file: str,
    segments: list[SegmentMetadata],
    database: MasterDatabase,
    top_k: int = 10,
) -> tuple[RecordingAlignment, list[tuple[Alignment, SegmentAlignment]]] | None:
    """
    Verify an entire short recording as ONE alignment problem
    (Invariant 4): candidate generation and verification run exactly
    once, against the aggregated word sequence of every Whisper
    segment belonging to this recording -- never per-segment.

    DECISION: per-segment output compatibility. build_segment_alignment.py's
    existing output (segment_alignments.pkl) is one SegmentAlignment
    per real Whisper segment. Since verification only produced ONE
    result for the whole recording, there is no independently-verified
    sub-position for any single constituent segment -- so every real
    segment in this recording is given a SegmentAlignment carrying the
    SAME recording-level master_start/master_end/confidence, rather
    than guessing a proportional sub-split. This is honest about what
    was actually verified. A proportional word-count-based sub-split
    is a reasonable improvement but not implemented here -- see
    "Suggested improvements" in the accompanying report.
    """

    aggregate = build_aggregate_segment(segments)

    candidates = generate_candidates(
        aggregate,
        database,
        top_k=top_k,
    )

    if not candidates:
        return None

    verify_result = verify_candidates(
        aggregate,
        candidates,
        database,
    )

    if verify_result is None or verify_result[0] is None:
        return None

    alignment, alternative_confidences = verify_result

    master_indices = [
        t.master_index for t in alignment.traceback
        if t.master_index not in (None, -1)
    ]
    first_word = min(master_indices) if master_indices else alignment.master_anchor
    last_word = max(master_indices) if master_indices else alignment.master_anchor

    recording_alignment = RecordingAlignment(
        recording_file=recording_file,
        first_word=first_word,
        last_word=last_word,
        matched_segments=len(segments),
        confidence=alignment.similarity,
        coverage=alignment.statistics.coverage,
    )

    per_segment_results = []
    for segment in segments:
        segment_alignment = SegmentAlignment(
            segment_id=segment.id,
            recording_file=recording_file,
            master_start=first_word,
            master_end=last_word,
            word_count=len(segment.word_ids),
            confidence=alignment.similarity,
            candidate_count=len(candidates),
            verified=True,
            best_candidate=0,
            top_candidates=candidates,
            alternative_alignments=alternative_confidences,
        )
        per_segment_results.append((alignment, segment_alignment))

    return recording_alignment, per_segment_results


def align_long_recording(
    recording_file: str,
    segments: list[SegmentMetadata],
    database: MasterDatabase,
    top_k: int = 10,
) -> tuple[RecordingAlignment, list[tuple[Alignment, SegmentAlignment]]] | None:
    """
    Verify a long recording's Whisper segments individually
    (Invariant 5), then summarize into one RecordingAlignment.
    """

    per_segment_results = []

    for segment in segments:
        result = align_long_segment(segment, database, top_k)
        if result is not None:
            per_segment_results.append(result)

    if not per_segment_results:
        return None

    starts = [sa.master_start for _, sa in per_segment_results]
    ends = [sa.master_end for _, sa in per_segment_results]
    confidences = [a.similarity for a, _ in per_segment_results]
    coverages = [a.statistics.coverage for a, _ in per_segment_results]

    recording_alignment = RecordingAlignment(
        recording_file=recording_file,
        first_word=min(starts),
        last_word=max(ends),
        matched_segments=len(per_segment_results),
        confidence=sum(confidences) / len(confidences),
        coverage=sum(coverages) / len(coverages),
    )

    return recording_alignment, per_segment_results


def align_recording(
    recording_file: str,
    segments: list[SegmentMetadata],
    database: MasterDatabase,
    top_k: int = 10,
) -> tuple[RecordingAlignment, list[tuple[Alignment, SegmentAlignment]]] | None:
    """
    Top-level entry point.

    NOTE: short-recording classification (is_short_recording /
    align_short_recording / build_aggregate_segment below) is
    postponed development, unchanged from the prior migration --
    disabled below. Every recording currently routes through
    align_long_recording regardless of word count.
    """

    # # Postponed development, unchanged from the prior migration.
    # attempt_alignment_repair(...)

    recording_words = [w for s in segments for w in s.canonical_words]

    # print("=" * 60)
    # print("RECORDING ROUTER")
    # print("=" * 60)
    # print(f"Recording : {recording_file}")
    # print(f"Segments  : {len(segments)}")
    # print(f"Words     : {len(recording_words)}")

    # if is_short_recording(recording_words):
    #     print("Strategy  : SHORT RECORDING")
    #     print("=" * 60)
    #     return align_short_recording(recording_file, segments, database, top_k)

    # print("Strategy  : LONG RECORDING")
    # print("=" * 60)
    return align_long_recording(recording_file, segments, database, top_k)