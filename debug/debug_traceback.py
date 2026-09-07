"""
Print the full traceback for a single segment.

Shows every MATCH / SUBSTITUTE / INSERT / DELETE operation
with the actual words, plus aggregate statistics.

Usage:
    python debug/debug_traceback.py                # default segment
    python debug/debug_traceback.py --segment 29   # specific segment
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle

ALIGNMENTS = "Data/alignment_debug.pkl"
DATABASE = "Data/master_database.pkl"

DEFAULT_SEGMENT = 0


def load_data():

    with open(ALIGNMENTS, "rb") as f:
        alignments = pickle.load(f)

    with open(DATABASE, "rb") as f:
        database = pickle.load(f)

    return alignments, database


def word_text(word_id, database):
    """Convert a word ID to text. -1 becomes <UNK>."""

    if word_id == -1:
        return "<UNK>"

    return database.id_to_word[word_id]


def print_traceback(alignment, database):
    """Print full traceback and statistics for one alignment."""

    print()
    print("=" * 60)
    print(f"TRACEBACK — Segment {alignment.segment_id}")
    print("=" * 60)
    print()

    matches = 0
    substitutions = 0
    insertions = 0
    deletions = 0

    for step in alignment.traceback:

        seg_word = word_text(step.segment_word, database)
        mst_word = word_text(step.master_word, database)

        op = step.operation

        if op == "MATCH":

            print(f"  MATCH        {seg_word}")
            matches += 1

        elif op == "SUBSTITUTE":

            print(f"  SUBSTITUTE   {seg_word} -> {mst_word}")
            substitutions += 1

        elif op == "INSERT":

            print(f"  INSERT       {mst_word}")
            insertions += 1

        elif op == "DELETE":

            print(f"  DELETE       {seg_word}")
            deletions += 1

    # --------------------------------------------------
    # Statistics
    # --------------------------------------------------

    total = matches + substitutions + insertions + deletions

    wer = (
        (substitutions + insertions + deletions)
        / max(total, 1)
    )

    print()
    print("-" * 60)
    print("Statistics")
    print("-" * 60)
    print()

    print(f"Matches : {matches}")
    print(f"Subs    : {substitutions}")
    print(f"Insert  : {insertions}")
    print(f"Delete  : {deletions}")
    print(f"Total   : {total}")

    print()
    print(f"WER     : {wer:.4f}")
    print(f"Conf    : {alignment.similarity:.4f}")

    print()
    print("=" * 60)


def main():

    parser = argparse.ArgumentParser(
        description="Print the full traceback for a segment."
    )

    parser.add_argument(
        "--segment", type=int, default=None,
        help=f"Segment ID to inspect (default: {DEFAULT_SEGMENT})"
    )

    args = parser.parse_args()

    alignments, database = load_data()

    target_id = (
        args.segment
        if args.segment is not None
        else DEFAULT_SEGMENT
    )

    # Find alignment
    alignment = None

    for a in alignments:
        if a.segment_id == target_id:
            alignment = a
            break

    if alignment is None:
        print(f"No alignment found for Segment {target_id}.")
        return

    print_traceback(alignment, database)


if __name__ == "__main__":
    main()
