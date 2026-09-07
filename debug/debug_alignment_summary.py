"""
Print project-wide alignment statistics.

Usage:
    python debug/debug_alignment_summary.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pickle
from statistics import mean

ALIGNMENTS = "Data/alignment_debug.pkl"
SEGMENTS = "Data/segment_metadata.pkl"

CONFIDENCE_THRESHOLD = 0.50


def debug_alignment_summary():

    with open(ALIGNMENTS, "rb") as f:
        alignments = pickle.load(f)

    with open(SEGMENTS, "rb") as f:
        segments = pickle.load(f)

    if not alignments:
        print("No alignments found.")
        return

    total = len(alignments)
    total_segments = len(segments)

    # --------------------------------------------------
    # Verified / Failed
    # --------------------------------------------------

    verified = [
        a for a in alignments
        if a.similarity >= CONFIDENCE_THRESHOLD
    ]

    failed = [
        a for a in alignments
        if a.similarity < CONFIDENCE_THRESHOLD
    ]

    verified_count = len(verified)
    failed_count = len(failed)

    # --------------------------------------------------
    # Confidence
    # --------------------------------------------------

    confidences = [
        a.similarity
        for a in alignments
    ]

    # --------------------------------------------------
    # Statistics
    # --------------------------------------------------

    wers = [
        a.statistics.word_error_rate
        for a in alignments
    ]

    match_ratios = [
        a.statistics.match_ratio
        for a in alignments
    ]

    match_counts = [
        a.statistics.matches
        for a in alignments
    ]

    anchor_counts = [
        len(a.anchors)
        for a in alignments
    ]

    traceback_lengths = [
        len(a.traceback)
        for a in alignments
    ]

    verified_words = [
        a.verified_words
        for a in alignments
    ]

    # --------------------------------------------------
    # Longest anchor across all alignments
    # --------------------------------------------------

    longest_anchor = 0

    for alignment in alignments:

        if alignment.anchors:

            longest_anchor = max(

                longest_anchor,

                max(
                    anchor.run_length
                    for anchor in alignment.anchors
                )

            )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("ALIGNMENT SUMMARY")
    print("=" * 60)

    print()
    print(f"Segments processed : {total_segments}")
    print(f"Alignments         : {total}")
    print(f"Verified           : {verified_count}")
    print(f"Failed             : {failed_count}")

    print()

    print(f"Average confidence : {mean(confidences):.3f}")
    print(f"Highest confidence : {max(confidences):.3f}")
    print(f"Lowest confidence  : {min(confidences):.3f}")

    print()

    print(f"Average WER        : {mean(wers):.3f}")
    print(f"Average match ratio: {mean(match_ratios):.3f}")
    print(f"Average matches    : {mean(match_counts):.1f}")

    print()

    print(f"Average anchors    : {mean(anchor_counts):.1f}")
    print(f"Longest anchor     : {longest_anchor}")

    print()

    print(f"Average traceback  : {mean(traceback_lengths):.1f}")
    print(f"Average verified   : {mean(verified_words):.1f}")

    print()
    print("=" * 60)

    # --------------------------------------------------
    # Top 10 Best
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("TOP 10 BEST")
    print("=" * 60)

    top = sorted(

        alignments,

        key=lambda x: x.similarity,

        reverse=True,

    )[:10]

    for alignment in top:

        print(

            f"Confidence : {alignment.similarity:.4f}  "

            f"Segment {alignment.segment_id:<4}  "

            f"Matches {alignment.statistics.matches:<3}  "

            f"WER {alignment.statistics.word_error_rate:.4f}  "

            f"Anchors {len(alignment.anchors)}"

        )

    # --------------------------------------------------
    # Bottom 10
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("BOTTOM 10")
    print("=" * 60)

    bottom = sorted(

        alignments,

        key=lambda x: x.similarity,

    )[:10]

    for alignment in bottom:

        print(

            f"Confidence : {alignment.similarity:.4f}  "

            f"Segment {alignment.segment_id:<4}  "

            f"Matches {alignment.statistics.matches:<3}  "

            f"WER {alignment.statistics.word_error_rate:.4f}  "

            f"Anchors {len(alignment.anchors)}"

        )

    print()
    print("=" * 60)


if __name__ == "__main__":
    debug_alignment_summary()