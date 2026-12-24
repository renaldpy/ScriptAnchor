"""
Interactive terminal reviewer for transcript corrections.

For each unknown phrase (highest frequency first):
  - shows the phrase, how often it occurs, and its transcript context
  - shows the master-script window the containing segment(s) aligned to
    (from segment_alignments.pkl, produced by build_segment_alignment.py)
  - prompts for a correction, or lets you skip / quit
  - on a correction: saves it, finds every affected segment, rebuilds
    just those segments, and writes segment_metadata.pkl back out

Run this after build_segment_metadata.py and build_segment_alignment.py
have both produced their pickles. Any corrections applied here change
segment_metadata.pkl, so re-run build_segment_alignment.py afterwards
to realign with the corrected text.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle

from utils.models import TranscriptCorrection
from engine.collect_unknown_phrases import collect_unknown_phrases
from engine.transcript_collection_storage import (
    load_transcript_corrections,
    upsert_correction,
)
from engine.find_affected_segments import find_affected_segments
from engine.recording_alignment_builder import is_usable_segment_alignment
from engine.rebuild_corrected_segments import rebuild_corrected_segments


MASTER_DATABASE = "Data/master_database.pkl"
SEGMENT_METADATA = "Data/segment_metadata.pkl"
SEGMENT_ALIGNMENTS = "Data/segment_alignments.pkl"

# Words of master-script context to show on each side of a segment's
# aligned window, and how many distinct segments to print per phrase
# before summarizing the rest.
MASTER_CONTEXT_WINDOW = 8
MAX_SEGMENTS_SHOWN = 3


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_segment_metadata(segment_metadata, path=SEGMENT_METADATA):
    with open(path, "wb") as f:
        pickle.dump(segment_metadata, f)


def get_master_context(database, alignment, window=30):
    # database.id_to_word is a deduped vocabulary (word id -> string), not
    # the master script in order; master_word_ids is the actual per-position
    # sequence of vocab ids, and master_start/master_end are positions into
    # THAT -- indexing id_to_word directly by position produced word salad.
    word_count = len(database.master_word_ids)

    lo = max(0, alignment.master_start - window)
    hi = min(word_count, alignment.master_end + 1 + window)

    master_words = [database.id_to_word[wid] for wid in database.master_word_ids[lo:hi]]
    return " ".join(master_words)



def _resolve_master_context(segment_id, alignments_by_segment, database, window=MASTER_CONTEXT_WINDOW):
    """
    Render the master-script window a segment aligned to. This is the
    *segment's* aligned window (master_start/master_end from
    segment_alignments.pkl), not a per-token alignment -- every
    unknown phrase inside the same segment shares this same window.

    Returns a placeholder string if the segment has no alignment on
    record (e.g. alignment failed validation, or hasn't been run yet),
    or if its alignment isn't "usable" (same verified/coherent bar the
    chain-timeline pipeline applies before trusting master_start/
    master_end for anything -- an unverified or incoherent alignment
    would show the wrong script text here too).
    """
    alignment = alignments_by_segment.get(segment_id)
    if alignment is None or not is_usable_segment_alignment(alignment):
        return "(no alignment found for this segment)"

    return get_master_context(database, alignment, window=window)




def _print_phrase(phrase_key, phrase, segments_by_id, alignments_by_segment, database):
    print()
    print("=" * 70)
    print(f'UNKNOWN PHRASE: "{phrase_key}"   (seen {phrase.frequency}x)')
    print("=" * 70)

    seen_segments = set()

    for occurrence in phrase.occurrences:
        if occurrence.segment_id in seen_segments:
            continue

        if len(seen_segments) >= MAX_SEGMENTS_SHOWN:
            total_segments = len({o.segment_id for o in phrase.occurrences})
            print(f"\n  ... and {total_segments - len(seen_segments)} more segment(s)")
            break

        seen_segments.add(occurrence.segment_id)
        segment = segments_by_id.get(occurrence.segment_id)

        header = f"Segment {occurrence.segment_id}"
        if segment is not None:
            header += f"  ({segment.recording_file})"
        print(f"\n  {header}")

        print(f"    Original   : {segment.text}")

        master_context = _resolve_master_context(
            occurrence.segment_id, alignments_by_segment, database
        )
        print(f"    Master     : ...{master_context}...")

        print(
            "    Canonical : "
            + " ".join(segment.canonical_words)
        )


def _prompt_for_correction(original_tokens):
    """
    Ask the reviewer what the phrase should be corrected to.
    Returns a TranscriptCorrection, the string "skip", or "quit".
    """
    print()
    print(f"  Original tokens: {original_tokens}")
    response = input(
        "  Enter corrected text (Enter to skip, 'q' to quit): "
    ).strip()

    if response == "":
        return "skip"
    if response.lower() == "q":
        return "quit"

    return TranscriptCorrection(
        original_tokens=original_tokens,
        corrected_tokens=response.split(),
    )


def review():
    database = _load(MASTER_DATABASE)
    segment_metadata = _load(SEGMENT_METADATA)

    try:
        alignments = _load(SEGMENT_ALIGNMENTS)
        alignments_by_segment = {a.segment_id: a for a in alignments}
    except FileNotFoundError:
        print(
            "(No segment_alignments.pkl found -- master context will be "
            "unavailable. Run build_segment_alignment.py first for full "
            "context.)\n"
        )
        alignments_by_segment = {}

    segments_by_id = {s.id: s for s in segment_metadata}

    corrections = load_transcript_corrections()

    phrases = collect_unknown_phrases(segment_metadata)

    if not phrases:
        print("No unknown phrases found. Nothing to review.")
        return

    print(f"Found {len(phrases)} unknown phrase(s), highest frequency first.")

    applied_count = 0

    for phrase_key, phrase in phrases.items():

        # Already has a correction on file (e.g. from a previous run
        # of this script)? Nothing new to review.
        if tuple(phrase_key.split()) in corrections:
            continue

        _print_phrase(phrase_key, phrase, segments_by_id, alignments_by_segment, database)

        # Use the actual casing seen in the transcript for the stored
        # correction key, not the lowercase grouping key.
        original_tokens = phrase.occurrences[0].unknown_tokens

        result = _prompt_for_correction(original_tokens)

        if result == "quit":
            print("\nStopping review.")
            break
        if result == "skip":
            continue

        correction = result
        corrections = upsert_correction(correction)

        affected_ids = find_affected_segments(correction.original_tokens, segment_metadata)

        segment_metadata = rebuild_corrected_segments(
            affected_ids, segment_metadata, database, corrections
        )
        segments_by_id = {s.id: s for s in segment_metadata}

        _save_segment_metadata(segment_metadata)
        applied_count += 1

        print(f"  -> Applied. Rebuilt {len(affected_ids)} segment(s): {affected_ids}")

    print()
    print("=" * 70)
    print(f"Review complete. {applied_count} correction(s) applied.")
    if applied_count:
        print("Re-run build_segment_alignment.py to realign with the corrected text.")
    print("=" * 70)


if __name__ == "__main__":
    review()