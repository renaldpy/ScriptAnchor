"""
Debug the candidate generator for a specific segment.

Shows all n-gram hits, vote accumulation, and final ranked candidates.

Usage:
    python debug/debug_candidate_generator.py                # default segment
    python debug/debug_candidate_generator.py --segment 29   # specific segment
    python debug/debug_candidate_generator.py --top-k 20     # more candidates
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle

from utils.debug import ids_to_text, master_window
from engine.candidate_generator import generate_candidates

DATABASE = "Data/master_database.pkl"
SEGMENTS = "Data/segment_metadata.pkl"

DEFAULT_SEGMENT = 571
DEFAULT_TOP_K = 10


def load_data():

    with open(DATABASE, "rb") as f:
        database = pickle.load(f)

    with open(SEGMENTS, "rb") as f:
        segments = pickle.load(f)

    return database, segments


def main():

    parser = argparse.ArgumentParser(
        description="Debug candidate generation for a segment."
    )

    parser.add_argument(
        "--segment", type=int, default=None,
        help=f"Segment ID to debug (default: {DEFAULT_SEGMENT})"
    )

    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"Number of candidates (default: {DEFAULT_TOP_K})"
    )

    args = parser.parse_args()

    database, segments = load_data()

    target_id = (
        args.segment
        if args.segment is not None
        else DEFAULT_SEGMENT
    )

    # Find segment by ID
    segment = None

    for s in segments:
        if s.id == target_id:
            segment = s
            break

    if segment is None:
        print(f"Segment {target_id} not found.")
        return

    # --------------------------------------------------
    # Segment info
    # --------------------------------------------------

    print()
    print("=" * 60)
    print(f"CANDIDATE GENERATOR — Segment {segment.id}")
    print("=" * 60)

    print()
    print(f"Text            : {segment.text}")
    print(f"Words           : {segment.words}")
    print(f"Canonical Words : {segment.canonical_words}")
    print(f"Word IDs        : {segment.word_ids}")
    print(f"Unknown         : {segment.unknown_words}")

    # --------------------------------------------------
    # Generate candidates
    # --------------------------------------------------

    candidates = generate_candidates(
        segment,
        database,
        top_k=args.top_k,
    )

    print()
    print("=" * 60)
    print(f"CANDIDATES ({len(candidates)})")
    print("=" * 60)

    for i, candidate in enumerate(candidates, start=1):

        print()
        print(f"#{i}")
        print(f"  Start       : {candidate.start}")
        print(f"  Vote Score  : {candidate.score:.3f}")
        print(f"  Evidence    : {candidate.matches}")

        preview_start = candidate.start
        preview_end = min(
            preview_start + len(segment.word_ids) + 5,
            database.word_count,
        )

        # ---------------------------------------------
        # ID representation (used by alignment)
        # ---------------------------------------------

        preview_ids = database.master_word_ids[
            preview_start:preview_end
        ]

        master_words = ids_to_text(
            preview_ids,
            database,
        )

        # ---------------------------------------------
        # Sentence representation
        # ---------------------------------------------

        master_canonical = database.master_canonical_words[
            preview_start:preview_end
        ]

        # ---------------------------------------------
        # Sentence metadata
        # ---------------------------------------------

        sentence_id = database.master_sentence_ids[preview_start]

        sentence_start, sentence_end = (
            database.sentence_ranges[sentence_id]
        )

        sentence = database.master_canonical_words[
            sentence_start:sentence_end
        ]

        print(f"  Master IDs      : {master_words}")
        print(f"  Master Sentence : {master_canonical}")

        print()
        print(f"  Sentence ID     : {sentence_id}")
        print(f"  Sentence Range  : {sentence_start}:{sentence_end}")
        print(f"  Full Sentence   : {' '.join(sentence)}")

        print()
        print("  Evidence:")

        for evidence in candidate.evidence[:5]:

            print(
                f"    {evidence.gram_text:<30}"
                f" weight={evidence.weight:6.2f}"
                f" offset={evidence.offset}"
                f" master_pos={evidence.master_position}"
            )

        if len(candidate.evidence) > 5:
            print(
                f"    ... ({len(candidate.evidence)-5} more)"
            )

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
