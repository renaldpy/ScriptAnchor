"""
run_phase1.py

Phase 1: place every recording on the timeline from its matched
master-script text, then export that timeline for editing software.

USAGE:
    python run_phase1.py

Inputs (produced by the earlier pipeline steps, read-only here):
    Data/segment_alignments.pkl    SegmentAlignment per segment
    Data/segment_metadata.pkl      SegmentMetadata per segment
    Data/alignment_debug.pkl       Alignment (with traceback) per segment
    Meta/Raw_Results/*.json        WhisperX output per recording
    RECORDINGS/*.m4a               audio, only read for its duration

Outputs:
    Exports/Master_Aligned_Audio.otio           DaVinci Resolve
    Exports/Master_Aligned_Audio_Premiere.xml   Premiere Pro (xmeml)
    Meta/Debug/phase1_report.txt                rate, placements, tracks

The placement decisions live in engine/phase1_timeline.py. This file
only loads the data, runs that seam, writes the exports, and reports.
"""

import pickle
import sys
from pathlib import Path

from engine.global_timeline import build_global_timeline
from engine.otio_export import (
    build_otio_timeline_result,
    write_otio,
    write_xmeml,
)
from engine.phase1_timeline import Phase1Timeline, RecordingInput, build_phase1_timeline
from engine.recording_alignment_builder import build_all_recording_alignments
from engine.recording_loader import load_all_recordings
from engine.recording_placement import collect_anchors
from engine.recording_timeline_layout import build_all_recording_timeline_layouts
from engine.timeline_export import build_export_plan
from utils.io import transcript_path
from utils.models import Recording, RecordingAlignment, TimelineExportSettings

SEGMENT_ALIGNMENTS_PATH = Path("Data/segment_alignments.pkl")
SEGMENT_METADATA_PATH = Path("Data/segment_metadata.pkl")
ALIGNMENTS_PATH = Path("Data/alignment_debug.pkl")
RAW_RESULTS_DIR = Path("Meta/Raw_Results")

EXPORT_DIR = Path("Exports")
OTIO_PATH = EXPORT_DIR / "Master_Aligned_Audio.otio"
XMEML_PATH = EXPORT_DIR / "Master_Aligned_Audio_Premiere.xml"
REPORT_PATH = Path("Meta/Debug/phase1_report.txt")

TIMELINE_NAME = "Master Aligned Audio"

# PLACEHOLDER: the export needs a frame rate and none was chosen yet.
# Audio-only tracks are time-based, so this only affects how positions
# are rounded to frames. Confirm the value before delivering an export.
TIMELINE_FPS = 25.0


def validate_inputs() -> None:
    required = (
        SEGMENT_ALIGNMENTS_PATH,
        SEGMENT_METADATA_PATH,
        ALIGNMENTS_PATH,
        RAW_RESULTS_DIR,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 1 input(s) missing:\n"
            + "\n".join(f"  - {path}" for path in missing)
        )


def _load_by_id(path: Path, id_field: str) -> dict[int, object]:
    with open(path, "rb") as handle:
        items = pickle.load(handle)
    return {getattr(item, id_field): item for item in items}


def _build_inputs(
    recordings: list[Recording],
    recording_alignments: dict[str, RecordingAlignment],
) -> list[RecordingInput]:
    segment_alignments = _load_by_id(SEGMENT_ALIGNMENTS_PATH, "segment_id")
    alignments = _load_by_id(ALIGNMENTS_PATH, "segment_id")
    segment_metadata = _load_by_id(SEGMENT_METADATA_PATH, "id")

    inputs = []
    for recording in recordings:
        anchors, _skipped = collect_anchors(
            recording, segment_alignments, alignments, segment_metadata,
        )
        inputs.append(
            RecordingInput(
                recording=recording,
                recording_alignment=recording_alignments.get(recording.recording_file),
                anchors=tuple(anchors),
                transcript_file=transcript_path(recording.recording_file),
            )
        )
    return inputs


def _write_report(timeline: Phase1Timeline, export_summary: dict) -> None:
    lines = ["PHASE 1 REPORT", "=" * 60, ""]

    rate = timeline.speaking_rate
    if rate is None:
        lines.append("Speaking rate: NOT MEASURED")
    else:
        lines.append(
            f"Speaking rate: {rate.words_per_second:.4f} words/second "
            f"(from {len(rate.per_recording)} recordings, "
            f"{len(rate.skipped)} skipped)"
        )
        for item in rate.per_recording:
            lines.append(f"  {item.recording_file}: {item.words_per_second:.4f} words/s")
        for name in rate.skipped:
            lines.append(f"  {name}: no rate (too few anchors or too short a span)")
    lines.append("")

    lines.append(f"Placed recordings   : {len(timeline.placements)}")
    lines.append(f"Unmatched recordings: {len(timeline.unmatched)}")
    lines.append("")

    drifts = sorted(p.median_word_drift for p in timeline.placements)
    if drifts:
        lines.append(
            f"Word drift (median distance of words from script time): "
            f"median={drifts[len(drifts) // 2]:.2f}s "
            f"p90={drifts[int(0.9 * (len(drifts) - 1))]:.2f}s"
        )
        lines.append("")

    lines.append("PLACEMENTS")
    for placement in timeline.placements:
        flag = "" if placement.reliable else "  [UNRELIABLE]"
        lines.append(
            f"  [{placement.timeline_start:9.3f} -> {placement.timeline_end:9.3f}] "
            f"{placement.recording_file} anchors={placement.anchor_count} "
            f"drift={placement.median_word_drift:.2f}s{flag}"
        )
    lines.append("")

    lines.append("UNMATCHED (listed off the placed tracks)")
    for name in timeline.unmatched:
        lines.append(f"  {name}")
    lines.append("")

    lines.append("TRACKS")
    for track in timeline.plan.tracks:
        lines.append(f"  Track {track.track_index} ({len(track.clips)} clips)")
        for clip in track.clips:
            lines.append(
                f"    [{clip.timeline_start:9.3f} -> {clip.timeline_end:9.3f}] "
                f"{clip.recording_file} ({clip.reason})"
            )
    lines.append("")

    lines.append("WARNINGS")
    lines.extend(f"  {warning}" for warning in timeline.warnings)
    lines.append("")

    lines.append("EXPORT")
    for key, value in export_summary.items():
        lines.append(f"  {key}: {value}")
    lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run() -> None:
    print("=" * 80)
    print("PHASE 1 PIPELINE")
    print("=" * 80)

    validate_inputs()

    print("[1] Loading recordings...")
    recordings = load_all_recordings(str(RAW_RESULTS_DIR))
    print(f"  {len(recordings)} recordings.")

    print("[2] Building recording alignments...")
    segment_alignments = _load_by_id(SEGMENT_ALIGNMENTS_PATH, "segment_id")
    recording_alignment_list = build_all_recording_alignments(
        recordings,
        list(segment_alignments.values()),
    )
    recording_alignments = {
        item.recording_file: item for item in recording_alignment_list
    }
    print(f"  {len(recording_alignments)} recordings have a coarse alignment.")

    print("[3] Placing recordings on the timeline...")
    timeline = build_phase1_timeline(_build_inputs(recordings, recording_alignments))
    rate = timeline.speaking_rate
    if rate is None:
        print(f"  {timeline.warnings[0]}")
    else:
        print(f"  Speaking rate: {rate.words_per_second:.4f} words/second.")
    print(f"  Placed {len(timeline.placements)}, unmatched {len(timeline.unmatched)}.")

    print("[4] Coverage diagnostic (does not affect the export)...")
    layouts = build_all_recording_timeline_layouts(recordings, recording_alignment_list)
    coverage = build_global_timeline(layouts)
    print(f"  Gaps={len(coverage.gaps)}, conflicts={len(coverage.conflicts)}.")

    print("[5] Exporting timeline...")
    export = build_export_plan(
        timeline.plan,
        TimelineExportSettings(fps=TIMELINE_FPS, timeline_name=TIMELINE_NAME),
    )
    result = build_otio_timeline_result(export)
    write_otio(result.otio_timeline, str(OTIO_PATH))
    write_xmeml(result.otio_timeline, str(XMEML_PATH))
    print(f"  Wrote {OTIO_PATH} and {XMEML_PATH}.")

    _write_report(timeline, {
        "clips written": result.clips_written,
        "clips skipped": result.clips_skipped,
        "missing media": ", ".join(result.missing_media) or "none",
        "frame rate (placeholder)": TIMELINE_FPS,
    })
    print(f"  Report: {REPORT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\nPhase 1 interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print("\nPHASE 1 FAILED", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
