import pickle
import json
from dataclasses import asdict

from engine.aligner import align_recording
from utils.models import (SegmentAlignment, MasterDatabase)
from utils.recordings import group_segments_by_recording


DATABASE = "Data/master_database.pkl"
SEGMENTS = "Data/segment_metadata.pkl"

# --------------------------------------------------
# Output files
# --------------------------------------------------

DEBUG_OUTPUT = "Data/alignment_debug.pkl"
DEBUG_OUTPUT_JSON = "Meta/alignment_debug.json"

OUTPUT = "Data/segment_alignments.pkl"
OUTPUT_JSON = "Meta/segment_alignments.json"

# recording-level output, additive
RECORDING_OUTPUT = "Data/recording_alignments.pkl"
RECORDING_OUTPUT_JSON = "Meta/recording_alignments.json"


def validate_alignment(segment_id, alignment, segment_alignment):
    """
    Sanity-check an alignment result.

    Returns True if valid, False if any check fails.
    Prints a warning instead of crashing.

    """

    if segment_alignment.master_start < 0:
        print(
            f"\n  *** Segment {segment_id} failed validation: "
            f"master_start is negative: "
            f"{segment_alignment.master_start} ***\n"
        )
        return False

    if segment_alignment.master_end < segment_alignment.master_start:
        print(
            f"\n  *** Segment {segment_id} failed validation: "
            f"master_end ({segment_alignment.master_end}) "
            f"< master_start ({segment_alignment.master_start}) ***\n"
        )
        return False

    if segment_alignment.confidence < 0:
        print(
            f"\n  *** Segment {segment_id} failed validation: "
            f"confidence is negative: "
            f"{segment_alignment.confidence} ***\n"
        )
        return False

    if segment_alignment.confidence > 1:
        print(
            f"\n  *** Segment {segment_id} failed validation: "
            f"confidence exceeds 1.0: "
            f"{segment_alignment.confidence} ***\n"
        )
        return False

    return True


def build_enriched_json(alignment, segment):
    """
    Build a self-sufficient JSON record for one alignment.

    """

    record = {

        "segment_id": alignment.segment_id,

        "recording": segment.recording_file,

        "segment_text": segment.text,

        "master_window": None,

        "confidence": alignment.similarity,

        "statistics": asdict(alignment.statistics),

        "anchors": [
            asdict(a) for a in alignment.anchors
        ],

        "traceback": [
            asdict(t) for t in alignment.traceback
        ],

        "candidate": asdict(alignment.candidate),

        "master_anchor": alignment.master_anchor,
        "segment_anchor": alignment.segment_anchor,
        "verified_words": alignment.verified_words,

    }

    return record


def segment_alignment():

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------

    with open(DATABASE, "rb") as f:
        database = pickle.load(f)

    with open(SEGMENTS, "rb") as f:
        segments = pickle.load(f)

    # --------------------------------------------------
    # Group by recording -- this is the actual architectural change.
    # Everything below this point still ultimately produces one
    # (Alignment, SegmentAlignment) pair per real Whisper segment,
    # exactly as before, so the rest of this function is close to
    # unchanged.
    # --------------------------------------------------

    recordings = group_segments_by_recording(segments)

    debug_alignments = []
    segment_alignments = []
    recording_alignments = []
    failed_segments = []

    total_recordings = len(recordings)

    # --------------------------------------------------
    # Align every recording
    # --------------------------------------------------

    for i, (recording_file, recording_segments) in enumerate(recordings.items(), start=1):

        print(
            f"[{i}/{total_recordings}] "
            f"Recording: {recording_file} "
            f"({len(recording_segments)} segment(s))"
        )

        result = align_recording(
            recording_file,
            recording_segments,
            database,
        )

        if result is None:
            continue

        recording_alignment, per_segment_results = result

        recording_alignments.append(recording_alignment)

        for alignment, seg_alignment in per_segment_results:

            # ----------------------------------------------
            # Validation checks (unchanged, per real segment)
            # ----------------------------------------------

            valid = validate_alignment(
                seg_alignment.segment_id,
                alignment,
                seg_alignment,
            )

            if not valid:
                failed_segments.append(seg_alignment.segment_id)
                continue

            debug_alignments.append(alignment)
            segment_alignments.append(seg_alignment)

    # --------------------------------------------------
    # Save debug pickle (unchanged format)
    # --------------------------------------------------

    with open(DEBUG_OUTPUT, "wb") as f:
        pickle.dump(
            debug_alignments,
            f
        )

    # --------------------------------------------------
    # Save enriched debug JSON (unchanged format)
    # --------------------------------------------------

    segment_map = {s.id: s for s in segments}

    debug_json = []

    for alignment in debug_alignments:

        seg = segment_map.get(alignment.segment_id)

        if seg is not None:
            record = build_enriched_json(alignment, seg)
        else:
            record = asdict(alignment)

        debug_json.append(record)

    with open(DEBUG_OUTPUT_JSON, "w", encoding="utf8") as f:
        json.dump(
            debug_json,
            f,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # Save production pickle (unchanged format)
    # --------------------------------------------------

    with open(OUTPUT, "wb") as f:
        pickle.dump(
            segment_alignments,
            f
        )

    # --------------------------------------------------
    # Save enriched production JSON (unchanged format)
    # --------------------------------------------------

    segment_json = []

    for seg_alignment in segment_alignments:

        record = asdict(seg_alignment)

        for alignment in debug_alignments:

            if alignment.segment_id == seg_alignment.segment_id:

                seg = segment_map.get(alignment.segment_id)

                if seg:
                    record["segment_text"] = seg.text
                    record["recording"] = seg.recording_file

                record["statistics"] = asdict(
                    alignment.statistics
                )

                record["anchors"] = [
                    asdict(a)
                    for a in alignment.anchors
                ]

                record["traceback"] = [
                    asdict(t)
                    for t in alignment.traceback
                ]

                break

        segment_json.append(record)

    with open(OUTPUT_JSON, "w", encoding="utf8") as f:
        json.dump(
            segment_json,
            f,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # save recording-level output (additive)
    # --------------------------------------------------

    with open(RECORDING_OUTPUT, "wb") as f:
        pickle.dump(recording_alignments, f)

    with open(RECORDING_OUTPUT_JSON, "w", encoding="utf8") as f:
        json.dump(
            [asdict(r) for r in recording_alignments],
            f,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # Finished
    # --------------------------------------------------

    print()
    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Recordings         : {total_recordings}")
    print(f"Recording Alignments: {len(recording_alignments)}")
    print(f"Debug Alignments   : {len(debug_alignments)}")
    print(f"Segment Alignments : {len(segment_alignments)}")

    if failed_segments:
        print(f"Failed Validation  : {len(failed_segments)}")
        print(f"Failed IDs         : {failed_segments}")

    print("=" * 80)


if __name__ == "__main__":
    segment_alignment()