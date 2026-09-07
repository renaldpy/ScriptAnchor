"""
run_phase1.py

Phase 1 pipeline orchestrator.

USAGE:
    python run_phase1.py

(No arguments needed -- there is no master-narration recording to
select anymore; see the note below.)

Runs the recording-to-master-script-timeline pipeline in dependency
order:

    Step 1  Load WhisperX recordings
    Step 2  Build recording-level alignment summaries
    Step 4  Place each WHOLE recording (not individual segments) on
            the master-SCRIPT-POSITION timeline
    Step 5  Analyze global coverage / gaps / overlaps
    Step 6  Rank overlapping recordings (primary vs alternate) --
            nothing is ever discarded
    Step 7  Convert selections into source-media clip plans: whole-
            recording source ranges, primaries laid out back-to-back
            on the final REAL-SECONDS timeline, alternates aligned to
            their primary's timeline position
    Step 8  Assign clips to non-overlapping audio tracks -- primaries
            land on Track 0, alternates on separate tracks

Step numbers 4-8 intentionally match the corresponding engine/*.py
module docstrings' own "Phase 1, Step N" labels. There is no separate
"Step 3" anymore: every recording in this project is an independent
segment/fragment reading of the master script -- there is no single
reference "master narration" recording, so there's nothing to build a
MasterTimeline from and no per-recording real-time anchor-placement
step is needed.

Individual WhisperX segments are placement EVIDENCE only, never
editorial units: Step 2's SegmentAlignment data establishes WHERE a
recording belongs in the master script, but the thing that actually
gets placed on the timeline -- and eventually exported -- is the
WHOLE recording file, start to finish, never a trimmed sub-range of
it. When multiple recordings genuinely overlap in what part of the
script they cover, the best one becomes primary and the rest become
alternates -- ALL of them survive into the final output, on separate
tracks, so nothing is silently deleted. See
engine/recording_timeline_layout.py, engine/editorial_timeline.py,
and engine/audio_clip_planner.py's own docstrings for the full
reasoning.

The engine modules remain responsible for actual algorithms. This
file is only the coordinator, artifact writer, and debug/report
driver.

Upstream prerequisite:
    Data/segment_alignments.pkl
    Meta/Raw_Results/*.json

(Data/master_database.pkl and Data/segment_metadata.pkl are NOT
loaded by this script. They were previously used only by the
now-removed master-narration/anchor-placement stage -- rebuilding a
MasterDatabase or repairing SegmentMetadata.canonical_mapping is no
longer something Phase 1 itself needs to do. If some OTHER script in
this project still depends on that repair happening, it should run
its own check rather than rely on this file as a side effect.)
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import sys
from pathlib import Path

from engine.audio_clip_planner import build_audio_clip_plans
from engine.editorial_timeline import build_editorial_timeline
from engine.global_timeline import build_global_timeline
from engine.recording_alignment_builder import build_all_recording_alignments
from engine.recording_loader import load_all_recordings
from engine.recording_timeline_layout import build_all_recording_timeline_layouts
from engine.track_assignment import assign_tracks


# ============================================================
# Paths
# ============================================================

SEGMENT_ALIGNMENTS_PATH = Path("Data/segment_alignments.pkl")
RAW_RESULTS_DIR = Path("Meta/Raw_Results")

OUTPUT_DATA_DIR = Path("Data")
OUTPUT_META_DIR = Path("Meta")
OUTPUT_DEBUG_DIR = Path("Meta/Debug")


# ============================================================
# Generic serialization helpers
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
        json.dump(
            _to_jsonable(obj),
            handle,
            indent=2,
            ensure_ascii=False,
        )


def _write_pickle(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


# ============================================================
# Validation / loading
# ============================================================


def validate_inputs() -> None:
    required_files = (SEGMENT_ALIGNMENTS_PATH,)

    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 1 input artifact(s) missing:\n"
            + "\n".join(f"  - {path}" for path in missing)
        )

    if not RAW_RESULTS_DIR.exists():
        raise FileNotFoundError(
            f"Raw WhisperX directory does not exist: {RAW_RESULTS_DIR}"
        )

    raw_files = sorted(RAW_RESULTS_DIR.glob("*.json"))
    if not raw_files:
        raise FileNotFoundError(
            f"No Raw_Results JSON files found in {RAW_RESULTS_DIR}"
        )


def _load_pickle(path: Path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_upstream():
    """
    Only Step 2's segment alignments are needed now -- the master
    database and segment metadata were exclusively used by the
    now-removed master-narration/anchor-placement stage.
    """
    return _load_pickle(SEGMENT_ALIGNMENTS_PATH)


# ============================================================
# Debug reports
# ============================================================


def _write_global_timeline_report(global_timeline) -> None:
    conflict_duration = sum(
        conflict.duration
        for conflict in global_timeline.conflicts
    )

    gap_duration = sum(
        gap.duration
        for gap in global_timeline.gaps
    )

    conflict_recordings = sorted({
        recording_file
        for conflict in global_timeline.conflicts
        for recording_file in conflict.recording_files
    })

    lines = [
        "GLOBAL TIMELINE REPORT",
        "=" * 60,
        "",
        f"Timeline extent       : {global_timeline.timeline_start:.3f} - "
        f"{global_timeline.timeline_end:.3f} (master-script word positions)",
        f"Total segments        : {len(global_timeline.segments)}",
        f"Coverage intervals    : {len(global_timeline.coverage)}",
        f"Gap count             : {len(global_timeline.gaps)}",
        f"Total missing duration: {gap_duration:.3f} (word positions)",
        f"Conflict count        : {len(global_timeline.conflicts)}",
        f"Conflict duration     : {conflict_duration:.3f} (word positions)",
        f"Recordings in conflict: {conflict_recordings}",
        "",
    ]

    _write_text(
        OUTPUT_DEBUG_DIR / "global_timeline_report.txt",
        "\n".join(lines),
    )


def _write_editorial_timeline_report(editorial_timeline) -> None:
    lines = [
        "EDITORIAL TIMELINE REPORT",
        "=" * 60,
        "",
        f"Timeline extent (word positions): {editorial_timeline.timeline_start:.3f} - "
        f"{editorial_timeline.timeline_end:.3f}",
        f"Selections: {len(editorial_timeline.selections)}",
        "",
    ]

    for selection in editorial_timeline.selections:
        source = selection.recording_file or "<GAP>"
        lines.append(
            f"[{selection.start:9.3f} -> {selection.end:9.3f}] "
            f"{source} "
            f"reason={selection.reason} "
            f"segment={selection.representative_segment_id} "
            f"confidence={selection.representative_confidence}"
        )

    _write_text(
        OUTPUT_DEBUG_DIR / "timeline_decisions_report.txt",
        "\n".join(lines),
    )


def _write_audio_clip_report(timeline_plan, failed_results) -> None:
    lines = [
        "AUDIO CLIP PLAN REPORT",
        "=" * 60,
        "",
        f"Final assembled duration: {timeline_plan.timeline_end:.3f}s",
        f"Successful clips        : {len(timeline_plan.clips)}",
        f"Failed clips            : {len(failed_results)}",
        "",
    ]

    for clip in timeline_plan.clips:
        lines.append(
            f"[{clip.timeline_start:9.3f} -> {clip.timeline_end:9.3f}] "
            f"{clip.recording_file} "
            f"source={clip.source_start:.3f}->{clip.source_end:.3f} "
            f"reason={clip.reason}"
        )

    _write_text(
        OUTPUT_DEBUG_DIR / "audio_clip_plan_report.txt",
        "\n".join(lines),
    )


def _write_track_assignment_report(track_plan) -> None:
    lines = [
        "TIMELINE TRACK ASSIGNMENT REPORT",
        "=" * 60,
        "",
        f"Timeline extent : {track_plan.timeline_start:.3f} - "
        f"{track_plan.timeline_end:.3f}",
        f"Track count     : {len(track_plan.tracks)}",
        "",
    ]

    for track in track_plan.tracks:
        lines.append(
            f"Track {track.track_index} ({len(track.clips)} clips):"
        )

        for clip in track.clips:
            lines.append(
                f"  [{clip.timeline_start:.3f} - {clip.timeline_end:.3f}] "
                f"{clip.recording_file} "
                f"source={clip.source_start:.3f}->{clip.source_end:.3f} "
                f"reason={clip.reason}"
            )

        lines.append("")

    _write_text(
        OUTPUT_DEBUG_DIR / "timeline_track_assignment_report.txt",
        "\n".join(lines),
    )


# ============================================================
# Save all artifacts
# ============================================================


def save_outputs(
    recording_alignments,
    layouts,
    global_timeline,
    editorial_timeline,
    timeline_plan,
    track_plan,
    failed_clip_results,
):
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_META_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    production = {
        "recording_alignments": recording_alignments,
        "recording_timeline_layouts": layouts,
        "global_timeline_map": global_timeline,
        "timeline_plan": timeline_plan,
        "audio_clip_plan_results": getattr(timeline_plan, "results", []),
        "timeline_track_plan": track_plan,
    }

    json_names = {
        "recording_alignments": "recording_alignments.json",
        "recording_timeline_layouts": "recording_timeline_layouts.json",
        "global_timeline_map": "global_timeline_map.json",
        "timeline_plan": "timeline_plan.json",
        "audio_clip_plan_results": "audio_clip_plan_results.json",
        "timeline_track_plan": "timeline_track_plan.json",
    }

    for name, object_value in production.items():
        _write_pickle(
            OUTPUT_DATA_DIR / f"{name}.pkl",
            object_value,
        )

        _write_json(
            OUTPUT_META_DIR / json_names[name],
            object_value,
        )

    if failed_clip_results:
        _write_json(
            OUTPUT_DEBUG_DIR / "audio_clip_errors.json",
            failed_clip_results,
        )

    _write_json(
        OUTPUT_DEBUG_DIR / "timeline_track_assignment.json",
        track_plan,
    )

    _write_json(
        OUTPUT_DEBUG_DIR / "timeline_decisions.json",
        editorial_timeline,
    )

    _write_json(
        OUTPUT_DEBUG_DIR / "phase1_summary.json",
        {
            "recordings": len(layouts),
            "recording_alignments": len(recording_alignments),
            "timeline_segments": len(global_timeline.segments),
            "coverage_intervals": len(global_timeline.coverage),
            "gaps": len(global_timeline.gaps),
            "conflicts": len(global_timeline.conflicts),
            "editorial_selections": len(editorial_timeline.selections),
            "successful_clips": len(timeline_plan.clips),
            "failed_clip_results": len(failed_clip_results),
            "tracks": len(track_plan.tracks),
            "final_assembled_duration_seconds": timeline_plan.timeline_end,
        },
    )

    _write_global_timeline_report(global_timeline)
    _write_editorial_timeline_report(editorial_timeline)
    _write_audio_clip_report(timeline_plan, failed_clip_results)
    _write_track_assignment_report(track_plan)


# ============================================================
# Pipeline
# ============================================================


def run() -> None:
    print("=" * 80)
    print("PHASE 1 PIPELINE")
    print("=" * 80)
    print()

    validate_inputs()

    segment_alignments_list = load_upstream()

    # --------------------------------------------------
    # STEP 1
    # --------------------------------------------------

    print("[STEP 1] Loading recordings...")

    recordings = load_all_recordings(
        str(RAW_RESULTS_DIR)
    )

    total_segments = sum(
        len(recording.segments)
        for recording in recordings
    )

    print(
        f"  Loaded {len(recordings)} recordings, "
        f"{total_segments} segments total."
    )

    # --------------------------------------------------
    # STEP 2
    # --------------------------------------------------

    print("\n[STEP 2] Building recording alignments...")

    recording_alignments = build_all_recording_alignments(
        recordings,
        segment_alignments_list,
    )

    print(
        f"  {len(recording_alignments)}/{len(recordings)} recordings "
        "have at least one usable segment alignment."
    )

    # --------------------------------------------------
    # STEP 4
    # --------------------------------------------------

    print("\n[STEP 4] Building recording timeline layouts...")

    layouts = build_all_recording_timeline_layouts(
        recordings,
        recording_alignments,
    )

    print(
        f"  Built {len(layouts)} recording timeline layouts."
    )

    # --------------------------------------------------
    # STEP 5
    # --------------------------------------------------

    print("\n[STEP 5] Building global timeline map...")

    global_timeline = build_global_timeline(layouts)

    print(
        f"  Timeline extent (master-script word positions): "
        f"{global_timeline.timeline_start:.3f} -> "
        f"{global_timeline.timeline_end:.3f}"
    )

    print(
        f"  Coverage={len(global_timeline.coverage)}, "
        f"gaps={len(global_timeline.gaps)}, "
        f"conflicts={len(global_timeline.conflicts)}"
    )

    # --------------------------------------------------
    # STEP 6
    # --------------------------------------------------

    print("\n[STEP 6] Resolving editorial timeline...")

    editorial_timeline = build_editorial_timeline(
        global_timeline
    )

    print(
        f"  Built {len(editorial_timeline.selections)} editorial selections."
    )

    # --------------------------------------------------
    # STEP 7
    # --------------------------------------------------

    print("\n[STEP 7] Building audio clip plans...")

    timeline_plan = build_audio_clip_plans(
        editorial_timeline,
        global_timeline.segments,
    )

    successful_clips = list(
        timeline_plan.clips
    )

    failed_results = [
        result
        for result in getattr(timeline_plan, "results", [])
        if getattr(result, "errors", None)
    ]

    print(
        f"  Successful clips: {len(successful_clips)}"
    )
    print(
        f"  Failed clips: {len(failed_results)}"
    )
    print(
        f"  Final assembled duration: {timeline_plan.timeline_end:.3f}s"
    )

    # --------------------------------------------------
    # STEP 8
    # --------------------------------------------------

    print("\n[STEP 8] Assigning tracks...")

    track_plan = assign_tracks(
        successful_clips
    )

    print(
        f"  Assigned {len(successful_clips)} clips across "
        f"{len(track_plan.tracks)} tracks."
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    save_outputs(
        recording_alignments=recording_alignments,
        layouts=layouts,
        global_timeline=global_timeline,
        editorial_timeline=editorial_timeline,
        timeline_plan=timeline_plan,
        track_plan=track_plan,
        failed_clip_results=failed_results,
    )

    print()
    print("=" * 80)
    print("PHASE 1 COMPLETE")
    print("=" * 80)
    print(f"Recordings              : {len(recordings)}")
    print(f"Recording alignments    : {len(recording_alignments)}")
    print(f"Timeline layouts        : {len(layouts)}")
    print(f"Timeline gaps           : {len(global_timeline.gaps)}")
    print(f"Timeline conflicts      : {len(global_timeline.conflicts)}")
    print(f"Editorial selections    : {len(editorial_timeline.selections)}")
    print(f"Audio clips             : {len(successful_clips)}")
    print(f"Clip failures           : {len(failed_results)}")
    print(f"Tracks                  : {len(track_plan.tracks)}")
    print(f"Final assembled duration: {timeline_plan.timeline_end:.3f}s")
    print()
    print(f"Production artifacts: {OUTPUT_DATA_DIR}")
    print(f"Debug artifacts     : {OUTPUT_DEBUG_DIR}")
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