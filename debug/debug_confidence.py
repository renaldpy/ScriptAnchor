"""
Sort all alignments by confidence and show the best / worst.

Usage:
    python debug/debug_confidence.py
    python debug/debug_confidence.py --top 20 --bottom 20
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


def load_data():

    with open(ALIGNMENTS, "rb") as f:
        alignments = pickle.load(f)

    with open(SEGMENTS, "rb") as f:
        segments = pickle.load(f)

    with open(DATABASE, "rb") as f:
        database = pickle.load(f)

    return alignments, segments, database


def print_alignment_detail(alignment, segment, database):
    """Print a compact summary of one alignment."""

    print()
    print("-" * 60)

    print(f"Confidence      : {alignment.similarity:.4f}")
    print(f"Segment         : {alignment.segment_id}")

    if segment:
        print(f"Recording       : {segment.recording_file}")
        print(f"Text            : {segment.text[:80]}")
        print(f"Canonical Text  : {' '.join(segment.canonical_words)}")
        print(f"Word IDs        : {segment.word_ids}")
        print(f"Unknown Words   : {segment.unknown_words}")

    stats = alignment.statistics

    print(
        f"Matches={stats.matches}  "
        f"Subs={stats.substitutions}  "
        f"Ins={stats.insertions}  "
        f"Del={stats.deletions}  "
        f"WER={stats.word_error_rate:.4f}"
    )

    # Show master window preview
    start = alignment.candidate.start    
    end = min(start + 20, database.word_count)

    # original_preview = database.master_words[start:end]
    original_preview = [
        database.id_to_word[word_id]
        for word_id in database.master_word_ids[start:end]
    ]

    debug_original_preview = [
        database.id_to_word[word_id]
        for word_id in database.master_word_ids[2155:2165]
    ]
    canonical_preview = database.master_canonical_words[start:end]

    print(f"Master Script     : {original_preview}")
    print(f"Canonical Script  : {canonical_preview}")

def main():

    parser = argparse.ArgumentParser(
        description="Rank alignments by confidence."
    )

    parser.add_argument(
        "--top", type=int, default=10,
        help="How many top alignments to show (default: 10)"
    )

    parser.add_argument(
        "--bottom", type=int, default=30,
        help="How many bottom alignments to show (default: 30)"
    )

    args = parser.parse_args()

    alignments, segments, database = load_data()

    # Build segment lookup
    segment_map = {
        s.id: s
        for s in segments
    }

    # Sort by confidence descending
    ranked = sorted(
        alignments,
        key=lambda a: a.similarity,
        reverse=True,
    )

    # --------------------------------------------------
    # Top N Best
    # --------------------------------------------------

    print()
    print("=" * 60)
    print(f"TOP {args.top} BEST")
    print("=" * 60)

    for alignment in ranked[:args.top]:

        seg = segment_map.get(alignment.segment_id)

        print_alignment_detail(
            alignment,
            seg,
            database,
        )

    # --------------------------------------------------
    # Bottom N
    # --------------------------------------------------

    print()
    print("=" * 60)
    print(f"BOTTOM {args.bottom}")
    print("=" * 60)

    for alignment in ranked[-args.bottom:]:

        seg = segment_map.get(alignment.segment_id)

        print_alignment_detail(
            alignment,
            seg,
            database,
        )

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
