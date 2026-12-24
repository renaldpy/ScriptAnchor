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

import sys
from pathlib import Path
from typing import Optional

from engine.global_timeline import build_global_timeline
from engine.otio_export import (
    build_otio_timeline_result,
    write_otio,
    write_xmeml,
)
from engine.phase1_timeline import Phase1Timeline, build_phase1_timeline
from engine.recording_alignment_builder import build_all_recording_alignments
from engine.recording_loader import load_all_recordings
from engine.recording_timeline_layout import build_all_recording_timeline_layouts
from engine.timeline_export import build_export_plan
from utils.models import TimelineExportSettings
from utils.phase1_inputs import (
    ALIGNMENTS_PATH,
    RAW_RESULTS_DIR,
    SEGMENT_ALIGNMENTS_PATH,
    SEGMENT_METADATA_PATH,
    build_inputs as _build_inputs,
    load_by_id as _load_by_id,
)
from utils.project_paths import ProjectPaths

EXPORT_DIR = Path("Exports")
OTIO_PATH = EXPORT_DIR / "Master_Aligned_Audio.otio"
XMEML_PATH = EXPORT_DIR / "Master_Aligned_Audio_Premiere.xml"
REPORT_PATH = Path("Meta/Debug/phase1_report.txt")

TIMELINE_NAME = "Master Aligned Audio"

# PLACEHOLDER: the export needs a frame rate and none was chosen yet.
# Audio-only tracks are time-based, so this only affects how positions
# are rounded to frames. Confirm the value before delivering an export.
TIMELINE_FPS = 25.0


def validate_inputs(paths: Optional[ProjectPaths] = None) -> None:
    """paths=None (the default) checks the module-level *_PATH constants
    above, unchanged from before this parameter existed."""
    if paths is None:
        required = (
            SEGMENT_ALIGNMENTS_PATH,
            SEGMENT_METADATA_PATH,
            ALIGNMENTS_PATH,
            RAW_RESULTS_DIR,
        )
    else:
        required = (
            paths.segment_alignments_path,
            paths.segment_metadata_path,
            paths.alignments_path,
            paths.raw_results_dir,
        )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 1 input(s) missing:\n"
            + "\n".join(f"  - {path}" for path in missing)
        )


def _write_report(
    timeline: Phase1Timeline, export_summary: dict, report_path: Path = REPORT_PATH
) -> None:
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

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run(paths: Optional[ProjectPaths] = None) -> Phase1Timeline:
    """Run Phase 1 end to end; return the placed timeline.

    paths=None (the default) reads and writes the same locations as
    before this parameter existed (Exports/, Meta/Debug/, Meta/Raw_Results,
    all relative to the current working directory). Pass a ProjectPaths
    to run against a different project's directory without chdir — the
    web layer (icm/roadmap/01_web-ui) needs this to run jobs for several
    projects without a shared, mutable "current directory".
    """
    print("=" * 80)
    print("PHASE 1 PIPELINE")
    print("=" * 80)

    validate_inputs(paths)

    raw_results_dir = paths.raw_results_dir if paths else RAW_RESULTS_DIR
    otio_path = paths.exports_dir / "Master_Aligned_Audio.otio" if paths else OTIO_PATH
    xmeml_path = (
        paths.exports_dir / "Master_Aligned_Audio_Premiere.xml" if paths else XMEML_PATH
    )
    report_path = paths.debug_dir / "phase1_report.txt" if paths else REPORT_PATH
    segment_alignments_path = (
        paths.segment_alignments_path if paths else SEGMENT_ALIGNMENTS_PATH
    )

    print("[1] Loading recordings...")
    recordings = load_all_recordings(str(raw_results_dir))
    print(f"  {len(recordings)} recordings.")

    print("[2] Building recording alignments...")
    segment_alignments = _load_by_id(segment_alignments_path, "segment_id")
    recording_alignment_list = build_all_recording_alignments(
        recordings,
        list(segment_alignments.values()),
    )
    recording_alignments = {
        item.recording_file: item for item in recording_alignment_list
    }
    print(f"  {len(recording_alignments)} recordings have a coarse alignment.")

    print("[3] Placing recordings on the timeline...")
    timeline = build_phase1_timeline(
        _build_inputs(recordings, recording_alignments, paths=paths)
    )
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
    write_otio(result.otio_timeline, str(otio_path))
    write_xmeml(result.otio_timeline, str(xmeml_path))
    print(f"  Wrote {otio_path} and {xmeml_path}.")

    _write_report(timeline, {
        "clips written": result.clips_written,
        "clips skipped": result.clips_skipped,
        "missing media": ", ".join(result.missing_media) or "none",
        "frame rate (placeholder)": TIMELINE_FPS,
    }, report_path=report_path)
    print(f"  Report: {report_path}")
    print("=" * 80)
    return timeline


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
