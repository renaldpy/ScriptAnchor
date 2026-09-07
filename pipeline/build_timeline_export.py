"""
build_timeline_export.py

Phase 1, Step 9 driver: load Step 8's MultitrackTimelinePlan, run the
export engine (engine/timeline_export.py -> engine/otio_export.py),
and write out the production artifacts plus human-inspectable debug
reports.

Structured in the four layers the spec calls for (Step 9.50), each a
clearly separated phase below rather than one large function:

    Layer 1  MultitrackTimelinePlan -> ExportTimeline
             (engine/timeline_export.py: validate, convert seconds to
             frames, re-validate in frame-space)

    Layer 2  ExportTimeline -> OTIO Timeline object
             (engine/otio_export.py: external media references,
             existence checks, gap representation)

    Layer 3  OTIO Timeline -> .otio file
             (engine/otio_export.py's write_otio())

    Layer 4  Human/debug reports
             (this file, below)

This script does the I/O, path/settings configuration, and reporting
that the engine modules deliberately don't -- matching this project's
existing split between engine/*.py (pure logic) and build_*.py/
run_phase1.py (pickle loading, JSON/report writing, console summary).

Uses the graceful build_export_plan_result() / build_otio_timeline_result()
entry points (not the strict build_export_plan()/build_otio_timeline())
so one bad clip or one missing media file doesn't abort the whole
export -- matching Step 7's established strict/result convention.
"""

import dataclasses
import json
import pickle
from pathlib import Path

from engine.timeline_export import build_export_plan_result
from engine.otio_export import build_otio_timeline_result, write_otio

from utils.models import TimelineExportSettings


# ============================================================
# Paths
# ============================================================

TIMELINE_TRACK_PLAN_PATH = Path("Data/timeline_track_plan.pkl")

EXPORT_PLAN_PICKLE = Path("Data/resolve_export_plan.pkl")
EXPORT_PLAN_JSON = Path("Meta/resolve_export_plan.json")

OTIO_OUTPUT = Path("Exports/Master_Aligned_Audio.otio")

DEBUG_DIR = Path("Meta/Debug")
EXPORT_PLAN_DEBUG_JSON = DEBUG_DIR / "resolve_export_plan_debug.json"
EXPORT_PLAN_REPORT = DEBUG_DIR / "resolve_export_plan_report.txt"
OTIO_DEBUG_JSON = DEBUG_DIR / "final_otio_export_debug.json"
OTIO_REPORT = DEBUG_DIR / "final_otio_export_report.txt"


# ============================================================
# Export settings (Step 9.7)
# ============================================================
#
# No project-wide settings system was found to reuse -- these are
# plain module constants, matching the existing convention elsewhere
# in this project (e.g. run_phase1.py's path constants). fps has no
# default in TimelineExportSettings itself; it's required explicitly
# here, on purpose (Step 9.7: "the exporter must require an explicit
# FPS").

FPS = 30.0
TIMELINE_NAME = "Master Aligned Audio"


def _build_settings() -> TimelineExportSettings:
    return TimelineExportSettings(
        fps=FPS,
        timeline_name=TIMELINE_NAME,
        sample_rate=None,
        allow_negative_timeline=False,
    )


# ============================================================
# Serialization helpers (same pattern as run_phase1.py)
# ============================================================


def _to_jsonable(obj):
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        try:
            return dataclasses.asdict(obj)
        except Exception:
            pass

    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(value) for value in obj]

    if isinstance(obj, dict):
        return {str(key): _to_jsonable(value) for key, value in obj.items()}

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    return str(obj)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(obj), handle, indent=2, ensure_ascii=False)


def _write_pickle(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


# ============================================================
# Error categorization for the debug JSON's `statistics` block
# ============================================================
#
# engine/timeline_export.py's error strings are deliberately specific
# (see that module) -- this categorizes them by matching substrings
# it fully controls, purely for the reporting breakdown Step 9.39
# asks for. This is a best-effort DISPLAY convenience, not a decision
# point -- the complete raw error text is always included alongside
# the category counts, so nothing is hidden even if a message doesn't
# match any category below.

def _categorize_clip_error(message: str) -> str:
    if "source_start" in message and "negative" in message:
        return "source_range_errors"
    if "source_end" in message and "not after source_start" in message:
        return "source_range_errors"
    if "timeline_start" in message and "negative" in message:
        return "timeline_range_errors"
    if "timeline_end" in message and "not after timeline_start" in message:
        return "timeline_range_errors"
    if "duration" in message and "tolerance" in message and "time-stretching" in message:
        return "duration_mismatches"
    if "frame range" in message and ("empty or inverted" in message):
        return "timeline_range_errors"
    if "frame duration" in message and "differ by" in message:
        return "duration_mismatches"
    return "other_errors"


# ============================================================
# Layer 4a -- resolve_export_plan report
# ============================================================


def _build_export_plan_debug_payload(export_result, settings) -> dict:
    export_timeline = export_result.export_timeline

    category_counts = {
        "source_range_errors": 0,
        "timeline_range_errors": 0,
        "duration_mismatches": 0,
        "frame_overlap_errors": 0,
        "other_errors": 0,
    }

    for clip_result in export_result.clip_results:
        for error in clip_result.errors:
            category_counts[_categorize_clip_error(error)] += 1

    for error in export_result.errors:
        if "overlap" in error.lower():
            category_counts["frame_overlap_errors"] += 1
        else:
            category_counts["other_errors"] += 1

    clip_count = (
        sum(len(track.clips) for track in export_timeline.tracks)
        if export_timeline is not None else 0
    )

    payload = {
        "timeline": (
            {
                "name": export_timeline.name,
                "fps": export_timeline.fps,
                "start_seconds": export_timeline.timeline_start_seconds,
                "end_seconds": export_timeline.timeline_end_seconds,
                "start_frame": export_timeline.timeline_start_frame,
                "end_frame": export_timeline.timeline_end_frame,
            }
            if export_timeline is not None else None
        ),
        "statistics": {
            "track_count": len(export_timeline.tracks) if export_timeline else 0,
            "clip_count": clip_count,
            **category_counts,
            "frame_duration_warnings": len(export_result.warnings),
        },
        "clips": [
            dataclasses.asdict(clip)
            for track in (export_timeline.tracks if export_timeline else [])
            for clip in track.clips
        ],
        "clip_errors": [
            {
                "recording_file": result.recording_file,
                "track_index": result.track_index,
                "timeline_start_seconds": result.timeline_start_seconds,
                "timeline_end_seconds": result.timeline_end_seconds,
                "errors": result.errors,
            }
            for result in export_result.clip_results
            if result.errors
        ],
        "structural_errors": export_result.errors,
        "warnings": export_result.warnings,
        "validation": {
            "valid": (
                export_timeline is not None
                and not export_result.errors
                and all(not r.errors for r in export_result.clip_results)
            ),
        },
    }

    return payload


def _format_export_plan_report(export_result, settings) -> str:
    export_timeline = export_result.export_timeline

    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("FINAL EXPORT PLAN")
    lines.append("=" * 60)
    lines.append("")

    if export_timeline is None:
        lines.append("EXPORT FAILED -- no valid timeline could be built.")
        lines.append("")
        for error in export_result.errors:
            lines.append(f"ERROR: {error}")
        return "\n".join(lines)

    lines.append("Timeline:")
    lines.append(f"    {export_timeline.name}")
    lines.append("")
    lines.append("FPS:")
    lines.append(f"    {export_timeline.fps:g}")
    lines.append("")
    lines.append("Timeline extent:")
    lines.append(
        f"    {export_timeline.timeline_start_seconds:.3f} -> "
        f"{export_timeline.timeline_end_seconds:.3f} sec"
    )
    lines.append("")
    lines.append("Frame extent:")
    lines.append(
        f"    {export_timeline.timeline_start_frame} -> "
        f"{export_timeline.timeline_end_frame}"
    )
    lines.append("")

    clip_count = sum(len(track.clips) for track in export_timeline.tracks)

    lines.append("Tracks:")
    lines.append(f"    {len(export_timeline.tracks)}")
    lines.append("")
    lines.append("Clips:")
    lines.append(f"    {clip_count}")
    lines.append("")

    lines.append("=" * 60)
    lines.append("VALIDATION")
    lines.append("=" * 60)
    lines.append("")

    clip_error_count = sum(
        1 for r in export_result.clip_results if r.errors
    )

    lines.append(f"Clip-level errors                  : {clip_error_count}")
    lines.append(f"Structural (track/timeline) errors : {len(export_result.errors)}")
    lines.append(f"Warnings                           : {len(export_result.warnings)}")
    lines.append("")

    valid = clip_error_count == 0 and not export_result.errors
    lines.append("RESULT:")
    lines.append(f"    {'VALID' if valid else 'ISSUES FOUND -- see below'}")
    lines.append("=" * 60)
    lines.append("")

    if export_result.errors:
        lines.append("STRUCTURAL ERRORS:")
        for error in export_result.errors:
            lines.append(f"  - {error}")
        lines.append("")

    for result in export_result.clip_results:
        if result.errors:
            lines.append(
                f"CLIP ERROR: {result.recording_file} "
                f"[{result.timeline_start_seconds:.3f} -> "
                f"{result.timeline_end_seconds:.3f}]"
            )
            for error in result.errors:
                lines.append(f"  - {error}")
            lines.append("")

    for track in export_timeline.tracks:

        lines.append(f"TRACK {track.track_index}")
        lines.append("-" * 60)

        for clip in track.clips:
            lines.append("Recording:")
            lines.append(f"    {clip.recording_file}")
            lines.append("")
            lines.append("Track:")
            lines.append(f"    A{clip.track_index + 1}")
            lines.append("")
            lines.append("Source:")
            lines.append(
                f"    {clip.source_start_seconds:.3f} -> "
                f"{clip.source_end_seconds:.3f} sec"
            )
            lines.append(
                f"    {clip.source_start_frame} -> {clip.source_end_frame} "
                f"frames"
            )
            lines.append("")
            lines.append("Timeline:")
            lines.append(
                f"    {clip.timeline_start_seconds:.3f} -> "
                f"{clip.timeline_end_seconds:.3f} sec"
            )
            lines.append(
                f"    {clip.timeline_start_frame} -> "
                f"{clip.timeline_end_frame} frames"
            )
            lines.append("")
            lines.append("Duration:")
            lines.append(
                f"    Source   = "
                f"{clip.source_end_frame - clip.source_start_frame} frames"
            )
            lines.append(
                f"    Timeline = "
                f"{clip.timeline_end_frame - clip.timeline_start_frame} frames"
            )
            lines.append("")
            lines.append("Status:")
            lines.append("    VALID")
            lines.append("-" * 60)

        lines.append("")

    return "\n".join(lines)


# ============================================================
# Layer 4b -- final_otio_export report
# ============================================================


def _build_otio_debug_payload(otio_result) -> dict:
    return {
        "clips_written": otio_result.clips_written,
        "clips_skipped": otio_result.clips_skipped,
        "missing_media": otio_result.missing_media,
        "errors": otio_result.errors,
        "validation": {
            "valid": (
                otio_result.otio_timeline is not None
                and not otio_result.missing_media
                and not otio_result.errors
            ),
        },
    }


def _format_otio_report(otio_result, otio_path: Path) -> str:
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("FINAL OTIO EXPORT")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Output file    : {otio_path}")
    lines.append(f"Clips written  : {otio_result.clips_written}")
    lines.append(f"Clips skipped  : {otio_result.clips_skipped}")
    lines.append(f"Missing media  : {len(otio_result.missing_media)}")
    lines.append("")

    if otio_result.missing_media:
        lines.append("MISSING MEDIA (replaced with a same-duration Gap):")
        for path in otio_result.missing_media:
            lines.append(f"  - {path}")
        lines.append("")

    valid = not otio_result.missing_media and not otio_result.errors
    lines.append("RESULT:")
    lines.append(f"    {'VALID' if valid else 'ISSUES FOUND -- see above'}")
    lines.append("=" * 60)

    return "\n".join(lines)


# ============================================================
# Pipeline
# ============================================================


def run() -> None:
    print("=" * 80)
    print("STEP 9 -- FINAL EXPORT")
    print("=" * 80)
    print()

    if not TIMELINE_TRACK_PLAN_PATH.exists():
        raise FileNotFoundError(
            f"Required input artifact missing: {TIMELINE_TRACK_PLAN_PATH}"
        )

    with open(TIMELINE_TRACK_PLAN_PATH, "rb") as handle:
        track_plan = pickle.load(handle)

    settings = _build_settings()

    # --------------------------------------------------
    # Layer 1: MultitrackTimelinePlan -> ExportTimeline
    # --------------------------------------------------

    print("[LAYER 1] Building export plan (seconds -> frames, validation)...")

    export_result = build_export_plan_result(track_plan, settings)

    clip_error_count = sum(
        1 for r in export_result.clip_results if r.errors
    )

    print(
        f"  Clips attempted: {len(export_result.clip_results)}, "
        f"clip-level errors: {clip_error_count}, "
        f"structural errors: {len(export_result.errors)}, "
        f"warnings: {len(export_result.warnings)}"
    )

    if export_result.export_timeline is None:
        raise RuntimeError(
            "Export plan could not be built at all -- "
            f"{export_result.errors}"
        )

    export_timeline = export_result.export_timeline
    clip_count = sum(len(t.clips) for t in export_timeline.tracks)

    print(
        f"  Export timeline: {len(export_timeline.tracks)} track(s), "
        f"{clip_count} clip(s), "
        f"extent {export_timeline.timeline_start_seconds:.3f} -> "
        f"{export_timeline.timeline_end_seconds:.3f}s "
        f"({export_timeline.timeline_start_frame} -> "
        f"{export_timeline.timeline_end_frame} frames @ {settings.fps}fps)"
    )

    _write_pickle(EXPORT_PLAN_PICKLE, export_timeline)
    _write_json(EXPORT_PLAN_JSON, export_timeline)

    export_plan_debug = _build_export_plan_debug_payload(export_result, settings)
    _write_json(EXPORT_PLAN_DEBUG_JSON, export_plan_debug)
    _write_text(
        EXPORT_PLAN_REPORT,
        _format_export_plan_report(export_result, settings),
    )

    # --------------------------------------------------
    # Layer 2 + 3: ExportTimeline -> OTIO -> .otio file
    # --------------------------------------------------

    print("\n[LAYER 2/3] Building OTIO timeline and writing .otio file...")

    otio_result = build_otio_timeline_result(export_timeline)

    print(
        f"  Clips written: {otio_result.clips_written}, "
        f"clips skipped (missing media): {otio_result.clips_skipped}"
    )

    if otio_result.missing_media:
        print(f"  *** {len(otio_result.missing_media)} recording(s) missing on disk ***")
        for path in otio_result.missing_media[:10]:
            print(f"    - {path}")

    write_otio(otio_result.otio_timeline, str(OTIO_OUTPUT))

    print(f"  Wrote {OTIO_OUTPUT}")

    _write_json(OTIO_DEBUG_JSON, _build_otio_debug_payload(otio_result))
    _write_text(OTIO_REPORT, _format_otio_report(otio_result, OTIO_OUTPUT))

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print()
    print("=" * 80)
    print("STEP 9 COMPLETE")
    print("=" * 80)
    print(f"Tracks                  : {len(export_timeline.tracks)}")
    print(f"Clips (export plan)     : {clip_count}")
    print(f"Clip-level errors       : {clip_error_count}")
    print(f"Structural errors       : {len(export_result.errors)}")
    print(f"OTIO clips written      : {otio_result.clips_written}")
    print(f"OTIO clips skipped      : {otio_result.clips_skipped}")
    print(f"Missing media           : {len(otio_result.missing_media)}")
    print()
    print(f"Production artifacts: {EXPORT_PLAN_PICKLE}, {OTIO_OUTPUT}")
    print(f"Debug artifacts     : {DEBUG_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    run()