"""
Shared per-segment metadata builder.

This factors out the per-segment logic that used to live inline in
build_segment_metadata.py's main loop, so that rebuild_corrected_segments
(Phase 7) can reuse the *exact same* pipeline for a handful of segments
instead of duplicating it.

Pipeline for one segment's raw text:

    raw text
      -> canonicalize_text()                          (US/UK normalization +
                                                         number normalization;
                                                         already implemented in
                                                         utils/canonical_pipeline.py,
                                                         unchanged by this feature)
      -> apply_transcript_corrections_with_mapping()   (this correction layer)
      -> vocabulary lookup against MasterDatabase.word_to_id

Alignment itself is untouched -- it continues to run afterwards, over
whatever segment_metadata.pkl this produces, exactly as it did before
this correction system existed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.canonical_pipeline import canonicalize_text
from utils.models import SegmentMetadata

from engine.apply_transcript_corrections import apply_transcript_corrections_with_mapping


def build_segment(
    segment_id: int,
    recording_file: str,
    text: str,
    database,
    corrections=None,
) -> SegmentMetadata:
    """
    Build a single SegmentMetadata from raw transcript text.

    `corrections` is the {tuple(original_tokens): corrected_tokens}
    dict from engine/transcript_correction_storage.py. Pass None (or
    {}) to build a segment with no corrections applied -- e.g. the
    very first run of build_segment_metadata.py, before any
    corrections exist yet.
    """
    text = text.strip()

    result, _ = canonicalize_text(text)

    canonical_words = result.canonical_words
    canonical_mapping = result.canonical_mapping

    if corrections:
        canonical_words, canonical_mapping = apply_transcript_corrections_with_mapping(
            canonical_words,
            canonical_mapping,
            corrections,
        )

    word_ids = []
    unknown = []

    for word in canonical_words:
        idx = database.word_to_id.get(word)
        if idx is None:
            word_ids.append(-1)
            unknown.append(word)
        else:
            word_ids.append(idx)

    return SegmentMetadata(
        id=segment_id,
        recording_file=recording_file,
        text=text,
        words=result.normalized_words,
        canonical_words=canonical_words,
        canonical_mapping=canonical_mapping,
        word_ids=word_ids,
        unknown_words=unknown,
    )