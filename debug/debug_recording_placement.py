"""
debug/debug_recording_placement.py

python debug/debug_recording_placement.py --index 0
python debug/debug_recording_placement.py --recording "RECORDINGS\\New Recording 223(1).m4a"
python debug/debug_recording_placement.py --all
python debug/debug_recording_placement.py --all --only-unreliable

Note on --index: indexes into the list of RECORDINGS, not individual
Whisper segments -- Step 3 operates at the recording level. Each
recording's diagnostic shows every one of its contributing WORD-level
anchors individually (Section 20 of the spec), so this covers
inspecting both "every/selected recording" and, within it, every
matched word's evidence.

============================================================
Data this script now needs (updated for the word-level anchor correction)
============================================================
- Data/segment_alignments.pkl   (SegmentAlignment, keyed by segment_id)
- Data/alignment_debug.pkl      (Alignment, with .traceback -- keyed by segment_id)
- Data/segment_metadata.pkl     (SegmentMetadata, with .canonical_mapping -- keyed by id)
- Data/master_database.pkl      (optional, only for sentence-id attachment)
- Meta/Raw_Results/*.json       (via recording_loader.load_all_recordings)
- --master-timeline <path>      (optional pickled MasterTimeline -- see
  engine/master_timing.py's module docstring for why this script can't
  build one itself: it requires the project's real canonicalization
  pipeline applied to a master narration, which isn't reimplemented here)

Without --master-timeline, this script still shows Step 1/2 data
(RecordingAlignmentView's summary) but skips placement, same as before.
"""

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from engine.recording_loader import load_all_recordings
from engine.recording_alignment_builder import build_recording_alignment
from engine.recording_placement import build_recording_placement_with_diagnostics


MASTER_DATABASE = "Data/master_database.pkl"
SEGMENT_ALIGNMENTS = "Data/segment_alignments.pkl"
ALIGNMENT_DEBUG = "Data/alignment_debug.pkl"
SEGMENT_METADATA = "Data/segment_metadata.pkl"
RAW_RESULTS_DIRECTORY = "Meta/Raw_Results"


def print_header(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def format_timestamp(seconds) -> str:
    """MM:SS.mmm -- matches run_alignment.py's own format_timestamp
    style for consistency across this project's tooling."""
    if seconds is None:
        return "N/A"
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    minutes, secs = divmod(seconds, 60)
    return f"{sign}{int(minutes):02d}:{secs:06.3f}"


def debug_recording(recording, segment_alignments, alignments, segment_metadata, timeline):
    """
    Prints the Section 20 diagnostic format for one recording, with
    anchors now shown per matched WORD rather than per matched segment.
    """

    print_header("RECORDING PLACEMENT")
    print(f"Recording:\n{recording.recording_file}")
    print()

    recording_alignment = build_recording_alignment(recording, segment_alignments)

    if recording_alignment is None:
        print("No usable RecordingAlignment for this recording (Step 2 found nothing "
              "verified/coherent) -- placement cannot be computed.")
        print("=" * 60)
        return

    ra = recording_alignment
    print(f"Master extent:\n{ra.first_word} \u2192 {ra.last_word}")
    print()
    print(f"Matched segments:\n{ra.matched_segments}")
    print()
    print(f"Confidence:\n{ra.confidence}")
    print()
    print(f"Coverage:\n{ra.coverage}")
    print()

    if timeline is None:
        print("No --master-timeline supplied -- cannot resolve master word positions "
              "to real timestamps, so no placement can be computed. Segment-level "
              "summary above is still valid Step 2 output.")
        print("=" * 60)
        return

    placement, anchors, inliers, skipped_misaligned = build_recording_placement_with_diagnostics(
        recording, recording_alignment, segment_alignments, alignments, segment_metadata, timeline,
    )

    if skipped_misaligned:
        print(f"*** {skipped_misaligned} anchor(s) skipped by the word-match safety "
              f"check (see engine/recording_placement.py's module docstring) ***")
        print()

    if placement is None:
        print("No word-level anchor has known master timing (every matched word's "
              "master position falls outside the narration's covered range, or "
              "every candidate anchor failed the safety check) -- placement cannot "
              "be computed.")
        print("=" * 60)
        return

    print(f"Candidate placement:\n{format_timestamp(placement.timeline_start)}")
    print()
    print(f"Supporting anchors ({len(anchors)} word(s)):")

    inlier_keys = {(a.segment_id, a.recording_word_index) for a in inliers}

    for anchor in anchors:
        is_inlier = (anchor.segment_id, anchor.recording_word_index) in inlier_keys
        flag = "" if is_inlier else "  <-- REJECTED (outlier)"
        print(f"Segment {anchor.segment_id}, word #{anchor.recording_word_index}:{flag}")
        print(f"    recording = {anchor.recording_time}")
        print(f"    master    = {anchor.master_word}")
        print(f"    implied   = {round(anchor.implied_offset, 3)}")
        print()

    print(f"Final placement:\n{placement.timeline_start} sec  "
          f"(timeline_end: {placement.timeline_end} sec)")
    print()
    print(f"Anchors used: {placement.anchor_count} / {len(anchors)}")
    print()
    print(f"Consistency:\n{'PASS' if placement.reliable else 'FAIL'}")
    print("=" * 60)


def load_timeline(path):
    if path is None:
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect Step 3 recording placement for one, several, or all recordings."
    )
    parser.add_argument("--index", type=int, default=None,
                         help="Debug a single recording by its position in the loaded list")
    parser.add_argument("--recording", type=str, default=None,
                         help="Debug a single recording by exact recording_file match")
    parser.add_argument("--all", action="store_true", help="Debug every recording")
    parser.add_argument("--only-unreliable", action="store_true",
                         help="With --all, only print recordings whose placement failed "
                              "the consistency check or couldn't be computed at all")
    parser.add_argument("--master-timeline", type=str, default=None,
                         help="Path to a pickled MasterTimeline (see module docstring)")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(SEGMENT_ALIGNMENTS, "rb") as f:
        segment_alignments = {sa.segment_id: sa for sa in pickle.load(f)}

    with open(ALIGNMENT_DEBUG, "rb") as f:
        alignments = {a.segment_id: a for a in pickle.load(f)}

    with open(SEGMENT_METADATA, "rb") as f:
        segment_metadata = {sm.id: sm for sm in pickle.load(f)}

    recordings = load_all_recordings(RAW_RESULTS_DIRECTORY)
    timeline = load_timeline(args.master_timeline)

    def run(recording):
        debug_recording(recording, segment_alignments, alignments, segment_metadata, timeline)

    def placement_for(recording):
        recording_alignment = build_recording_alignment(recording, segment_alignments)
        if timeline is None or recording_alignment is None:
            return None
        placement, _, _, _ = build_recording_placement_with_diagnostics(
            recording, recording_alignment, segment_alignments, alignments, segment_metadata, timeline,
        )
        return placement

    if args.recording is not None:
        matches = [r for r in recordings if r.recording_file == args.recording]
        if not matches:
            print(f"No recording found with recording_file == {args.recording!r}")
            return
        run(matches[0])
        return

    if not args.all:
        index = args.index if args.index is not None else 0
        if index >= len(recordings):
            print(f"Index {index} out of range (only {len(recordings)} recordings loaded)")
            return
        run(recordings[index])
        return

    reliable_count = 0
    unreliable_count = 0
    no_placement_count = 0

    for recording in recordings:
        if args.only_unreliable:
            p = placement_for(recording)
            if p is not None and p.reliable:
                reliable_count += 1
                continue

        run(recording)

        p = placement_for(recording)
        if p is None:
            no_placement_count += 1
        elif p.reliable:
            reliable_count += 1
        else:
            unreliable_count += 1

    print_header("OVERALL SUMMARY")
    print(f"Total recordings   : {len(recordings)}")
    print(f"Reliable placement : {reliable_count}")
    print(f"Unreliable         : {unreliable_count}")
    print(f"No placement       : {no_placement_count}")


if __name__ == "__main__":
    main()