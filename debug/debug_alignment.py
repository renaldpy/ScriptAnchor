"""
# debug just one segment, full detail
python debug/debug_alignment.py --index 278

# Traverse every segment, full detail for each (verbose, will be long)
python debug/debug_alignment.py --all

# Traverse every segment, but only show full details for the ones that FAILED to align
# (successful ones just get a one-line "[OK] Segment N: aligned" status)
python debug/debug_alignment.py --all --only-unaligned

# Same as above, skip re-printing the database inspection header
python debug/debug_alignment.py --all --only-unaligned --skip-db-inspection
"""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import pickle

from utils.ngrams import generate
from utils.debug import ids_to_text
from utils.recordings import group_segments_by_recording

from engine.candidate_generator import generate_candidates
from engine.verifier import verify_candidates
from engine.candidate_generator import choose_ngram_sizes
from engine.aligner import is_short_recording


from debug.printer import (
    print_segment,
    print_candidates,
    print_alignment,
    print_evidence,
)

DATABASE = "Data/master_database.pkl"
SEGMENTS = "Data/segment_metadata.pkl"

DEFAULT_SEGMENT_INDEX = 278
TOP_K = 10


# ==========================================================
# Loaders
# ==========================================================

def load_database():

    with open(DATABASE, "rb") as f:
        return pickle.load(f)


def load_segments():

    with open(SEGMENTS, "rb") as f:
        return pickle.load(f)


# ==========================================================
# Debug Helpers
# ==========================================================

def print_header(title):

    print()
    print("=" * 100)
    print(title)
    print("=" * 100)




def debug_ngrams(segment, database, ngram_size, verbose=True):

    if verbose:
        print_header(f"{ngram_size}-GRAM ANALYSIS")

    index = database.search_index[ngram_size]

    ngrams = list(generate(segment.word_ids, ngram_size))

    found = 0
    missing = 0

    for offset, gram in ngrams:

        text = ids_to_text(gram, database)

        matches = index.get(gram, [])

        if verbose:
            print(f"\nOffset : {offset}")
            print(f"Text   : {text}")
            print(f"IDs    : {gram}")
            print(f"Matches: {len(matches)}")
            print(f"NGRAM  : {ngram_size}")

        if matches:

            found += 1

            if verbose:
                preview = matches[:10]
                print(f"Positions: {preview}")
                if len(matches) > 10:
                    print("...")

        else:

            missing += 1

            if verbose:
                print("*** NOT FOUND ***")

    if verbose:
        print_header("NGRAM SUMMARY")
        print(f"Total ngrams : {len(ngrams)}")
        print(f"Found        : {found}")
        print(f"Missing      : {missing}")

    return found, missing


def print_database_inspection(database):

    print("=" * 80)
    print("DATABASE INSPECTION")
    print("=" * 80)

    print()

    print("Vocabulary Size:")
    print(database.vocabulary_size)

    print()

    print("Search Index Sizes")
    for n in (1, 2, 3):
        print(f"{n}-grams: {len(database.search_index[n])}")

    print()

    print("Word IDs")

    for i in [1, 15, 18, 31, 40, 45, 88, 204, 492]:
        if i in database.id_to_word:
            print(i, "->", database.id_to_word[i])

    print()

    first_key = next(iter(database.search_index[3]))

    print("First 3-gram Key:")
    print(first_key)
    print(type(first_key))

    print()

    print("Lookup Test")

    test = (18, 31, 204)

    print("Searching for:", test)
    print("Text:", " ".join(database.id_to_word[i] for i in test if i in database.id_to_word))

    matches = database.search_index[3].get(test)

    print("Matches:", matches)


# ==========================================================
# Per-segment processing
# ==========================================================

def process_segment(segment, database, top_k, verbose, recording_segments=None):
    """
    Runs candidate generation + verification for a single segment.
    Returns a dict summary: {id, aligned, found, missing, candidates, word_count, unknown_words}

    `recording_segments`, if provided, is the full ordered list of
    every SegmentMetadata sharing this segment's recording_file (see
    utils.recordings.group_segments_by_recording) -- used ONLY to
    print the true recording-level word count/classification
    alongside this segment's own, so the two are never confused with
    each other. This function still runs candidate generation /
    verification on `segment` alone (unchanged) -- it does not
    aggregate the recording's words itself; that's what
    engine.aligner.align_recording is for. This is single-segment
    debugging, showing what the real recording-level router would
    decide, not reimplementing it.

    When verbose=False, all the noisy step-by-step printing is suppressed —
    only a one-line status is left to the caller to print. Detailed output
    (segment dump, ngram breakdown, candidates, alignment/evidence) is only
    ever printed when verbose=True.
    """

    ngram_size = choose_ngram_sizes(
        len(segment.word_ids)
    )
        
    if verbose:
        print_header("SEGMENT")
        print_segment(segment)
        print()
        print("WORDS")
        print(segment.canonical_words)
        print()
        print("WORD IDS")
        print(segment.word_ids)
        print()
        print("UNKNOWN WORDS")
        print(segment.unknown_words)

    total_found = 0
    total_missing = 0

    for n in ngram_size:

        found, missing = debug_ngrams(
            segment,
            database,
            n,
            verbose=verbose
        )

        total_found += found
        total_missing += missing

    if verbose:
        print_header("CANDIDATE GENERATION")

    candidates = generate_candidates(
        segment,
        database,
        top_k=top_k,
    )

    if verbose:
        print(f"Candidates Generated: {len(candidates)}")
        print_candidates(candidates)
        print_header("VERIFICATION")

    alignment = verify_candidates(
        segment,
        candidates,
        database,
    )
    alignment_result = alignment[0]

    if verbose:
        if alignment_result is None:
            print("NO ALIGNMENT FOUND")
        else:
            print_alignment(alignment, database)
            print_evidence(alignment, database)

            print_header("ALIGNMENT ROUTING")
            print("Segment ID:", segment.id)
            print("Segment word count    :", len(segment.canonical_words))

            if recording_segments is not None:
                recording_words = [
                    w for s in recording_segments for w in s.canonical_words
                ]
                print("Recording             :", segment.recording_file)
                print("Recording segment count:", len(recording_segments))
                print("Recording word count   :", len(recording_words))
                print(
                    "Strategy (recording-level, the one that actually runs):",
                    "SHORT_RECORDING"
                    if is_short_recording(recording_words)
                    else "LONG_RECORDING",
                )
            else:
                print(
                    "(recording_segments not supplied -- pass --show-recording-context "
                    "or run via --all to see the true recording-level strategy; "
                    "this segment's own word count alone does NOT determine it)"
                )

            print("=" * 80)

            

        print_header("FINAL SUMMARY")
        print(f"Segment ID         : {segment.id}")
        print(f"Word Count         : {len(segment.canonical_words)}")
        print(f"Unknown Words      : {len(segment.unknown_words)}")
        print("Generated n-grams")

        for n in ngram_size:
            count = max(len(segment.word_ids) - n + 1, 0)
            print(f"  {n}-grams : {count}")
        print(f"Ngrams Found       : {total_found}")
        print(f"Ngrams Missing     : {total_missing}")
        print(f"Candidates         : {len(candidates)}")
        print(f"Aligned            : {'YES' if alignment_result else 'NO'}")

    return {
        "id": segment.id,
        "aligned": alignment_result is not None,
        "found": total_found,
        "missing": total_missing,
        "candidates": len(candidates),
        "word_count": len(segment.canonical_words),
        "unknown_words": len(segment.unknown_words),
    }


# ==========================================================
# Main
# ==========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect candidate generation / alignment for one or all segments."
    )
    parser.add_argument(
        "--index", type=int, default=None,
        help=f"Debug a single segment by index (default: {DEFAULT_SEGMENT_INDEX} if --all is not set)"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Traverse every segment instead of just one"
    )
    parser.add_argument(
        "--only-unaligned", action="store_true",
        help="With --all, show full detailed output only for segments that failed to align "
             "(aligned segments just get a one-line status). Ignored without --all."
    )
    parser.add_argument(
        "--top-k", type=int, default=TOP_K,
        help=f"Number of candidates to generate per segment (default: {TOP_K})"
    )
    parser.add_argument(
        "--skip-db-inspection", action="store_true",
        help="Skip the database inspection header (useful for quick --all reruns)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    database = load_database()
    segments = load_segments()
    recordings = group_segments_by_recording(segments)

    if not args.skip_db_inspection:
        print_database_inspection(database)

    if not args.all:
        # Single-segment mode — same behavior as the original script,
        # plus recording-level context for the routing label.
        index = args.index if args.index is not None else DEFAULT_SEGMENT_INDEX
        segment = segments[index]
        recording_segments = recordings.get(segment.recording_file)
        process_segment(segment, database, args.top_k, verbose=True,
                         recording_segments=recording_segments)
        return

    # --all mode: traverse every segment
    results = []

    for segment in segments:

        recording_segments = recordings.get(segment.recording_file)

        verbose = True
        if args.only_unaligned:
            # We don't know alignment status ahead of time, so run quietly
            # first, then re-run verbosely only if it turns out unaligned.
            verbose = False

        result = process_segment(segment, database, args.top_k, verbose=verbose,
                                  recording_segments=recording_segments)

        if args.only_unaligned:
            if result["aligned"]:
                print(f"[OK]      Segment {result['id']:>5}: aligned "
                      f"(candidates={result['candidates']}, "
                      f"ngrams found={result['found']}/{result['found'] + result['missing']})")
            else:
                print(f"[MISSING] Segment {result['id']:>5}: NOT ALIGNED — showing details below")
                # Re-run verbosely now that we know it failed
                process_segment(segment, database, args.top_k, verbose=True,
                                 recording_segments=recording_segments)
        else:
            print(f"[{'OK' if result['aligned'] else 'MISSING'}] "
                  f"Segment {result['id']:>5}: "
                  f"{'aligned' if result['aligned'] else 'NOT ALIGNED'}")

        results.append(result)

    # Aggregate summary across the whole run
    total = len(results)
    aligned_count = sum(1 for r in results if r["aligned"])
    unaligned_count = total - aligned_count
    unaligned_ids = [r["id"] for r in results if not r["aligned"]]




    print_header("OVERALL SUMMARY")
    print(f"Total segments    : {total}")
    print(f"Aligned           : {aligned_count}")
    print(f"Not aligned       : {unaligned_count}")
    if total:
        print(f"Alignment rate    : {aligned_count / total * 100:.1f}%")
    if unaligned_ids:
        print(f"Unaligned IDs     : {unaligned_ids}")


if __name__ == "__main__":
    main()