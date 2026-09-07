"""
Debug boundary refinement for a single segment.

Shows the segment text vs the master window side by side,
and prints a word-by-word diff (MATCH / SUB / INSERT / DELETE).

Usage:
    python debug/debug_boundary.py                # default segment
    python debug/debug_boundary.py --segment 29   # specific segment
    python debug/debug_boundary.py --all           # every segment
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle

from utils.debug import ids_to_text

ALIGNMENTS = "Data/alignment_debug.pkl"
SEGMENTS = "Data/segment_metadata.pkl"
DATABASE = "Data/master_database.pkl"

DEFAULT_SEGMENT = 0

SEP = "-" * 60


def load_data():

    with open(ALIGNMENTS, "rb") as f:
        alignments = pickle.load(f)

    with open(SEGMENTS, "rb") as f:
        segments = pickle.load(f)

    with open(DATABASE, "rb") as f:
        database = pickle.load(f)

    return alignments, segments, database


def print_boundary(alignment, segment, database):
    """Print detailed boundary analysis for one alignment."""

    print()
    print("=" * 60)
    print(f"Segment {alignment.segment_id}")
    print("=" * 60)

    # --------------------------------------------------
    # Segment text
    # --------------------------------------------------

    print()
    print("Segment Text")
    print(SEP)
    print(segment.text)

    # --------------------------------------------------
    # Master window
    # --------------------------------------------------

    candidate = alignment.candidate

    master_start = candidate.start
    master_end = master_start + len(segment.word_ids) - 1

    # Clamp to database bounds
    master_end = min(master_end, database.word_count - 1)

    master_ids = database.master_word_ids[
        master_start : master_end + 1
    ]

    master_text = ids_to_text(master_ids, database)

    print()
    print("Master Window")
    print(SEP)
    print(master_text)

    print()
    print(f"master_start : {master_start}")
    print(f"master_end   : {master_end}")

    # --------------------------------------------------
    # Word-by-word diff from traceback
    # --------------------------------------------------

    print()
    print("Difference")
    print(SEP)

    for step in alignment.traceback:

        seg_word = (
            "<UNK>"
            if step.segment_word == -1
            else database.id_to_word[step.segment_word]
        )

        master_word = (
            "<UNK>"
            if step.master_word == -1
            else database.id_to_word[step.master_word]
        )

        op = step.operation

        if op == "MATCH":
            print(f"  MATCH     {seg_word}")

        elif op == "SUBSTITUTE":
            print(f"  SUB       {seg_word} -> {master_word}")

        elif op == "INSERT":
            print(f"  INSERT    [+{master_word}]")

        elif op == "DELETE":
            print(f"  DELETE    [-{seg_word}]")

    # --------------------------------------------------
    # Quick statistics
    # --------------------------------------------------

    stats = alignment.statistics

    print()
    print(f"Confidence   : {alignment.similarity:.4f}")
    print(f"Matches      : {stats.matches}")
    print(f"Substitutions: {stats.substitutions}")
    print(f"Insertions   : {stats.insertions}")
    print(f"Deletions    : {stats.deletions}")
    print(f"WER          : {stats.word_error_rate:.4f}")


def main():

    parser = argparse.ArgumentParser(
        description="Debug boundary refinement."
    )

    parser.add_argument(
        "--segment", type=int, default=None,
        help=f"Segment ID to debug (default: {DEFAULT_SEGMENT})"
    )

    parser.add_argument(
        "--all", action="store_true",
        help="Print boundary info for every aligned segment"
    )

    args = parser.parse_args()

    alignments, segments, database = load_data()

    # Build a lookup: segment_id -> alignment
    alignment_map = {
        a.segment_id: a
        for a in alignments
    }

    # Build a lookup: segment_id -> segment
    segment_map = {
        s.id: s
        for s in segments
    }

    if args.all:

        for alignment in alignments:

            seg = segment_map.get(alignment.segment_id)

            if seg is None:
                print(
                    f"[WARN] Segment {alignment.segment_id} "
                    f"not found in metadata, skipping."
                )
                continue

            print_boundary(alignment, seg, database)

    else:

        target_id = (
            args.segment
            if args.segment is not None
            else DEFAULT_SEGMENT
        )

        alignment = alignment_map.get(target_id)

        if alignment is None:
            print(f"No alignment found for Segment {target_id}.")
            return

        seg = segment_map.get(target_id)

        if seg is None:
            print(f"Segment {target_id} not found in metadata.")
            return

        print_boundary(alignment, seg, database)


if __name__ == "__main__":
    main()
