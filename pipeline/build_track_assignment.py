"""
build_track_assignment.py

Phase 1, Step 8 driver: load Step 7's AudioClipPlans, run
engine/track_assignment.py's assign_tracks(), and write out both the
production artifact and a human-inspectable debug report.

This script does the I/O and printing that engine/track_assignment.py
deliberately doesn't -- the engine module stays pure (list[AudioClipPlan]
in, MultitrackTimelinePlan out), matching this project's existing split
between engine/*.py (pure logic) and build_*.py (pickle loading, JSON/
report writing, console summary).

ASSUMED INPUT PATH:
    Data/timeline_plan.pkl

    No build_audio_clip_plans.py driver has been written yet in this
    codebase, so this path is a naming-convention guess (matching
    engine/audio_clip_planner.py's TimelinePlan output), not a
    confirmed one -- update TIMELINE_PLAN below if Step 7's actual
    driver writes somewhere else. The pickle is expected to be a
    TimelinePlan (this script reads its `.clips` field); if your
    Step 7 driver instead pickles a bare list[AudioClipPlan], point
    TIMELINE_PLAN at that and skip the `.clips` access below.
"""

import json
import pickle
from dataclasses import asdict
from pathlib import Path

from engine.track_assignment import (
    assign_tracks,
    maximum_simultaneous_clips,
    count_overlap_regions,
)


TIMELINE_PLAN = "Data/timeline_plan.pkl"

OUTPUT = "Data/timeline_track_plan.pkl"
OUTPUT_JSON = "Meta/timeline_track_plan.json"

DEBUG_JSON = "Meta/Debug/timeline_track_assignment.json"
DEBUG_REPORT = "Meta/Debug/timeline_track_assignment_report.txt"

VISUALIZATION_WIDTH = 60
LABEL_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --------------------------------------------------
# Independent overlap re-check (Step 8.32)
# --------------------------------------------------

def _check_overlaps(track_plan) -> tuple[bool, list[dict]]:
    """
    Re-verify the core Step 8 invariant independently of
    assign_tracks()'s own internal assertion -- if that assertion had
    already fired, this script would never have gotten a plan object
    at all, so this exists to produce reportable DATA (for the debug
    JSON) rather than to catch anything assign_tracks() didn't.
    """

    violations = []

    for track in track_plan.tracks:
        for previous, current in zip(track.clips, track.clips[1:]):
            if previous.timeline_end > current.timeline_start:
                violations.append({
                    "track_index": track.track_index,
                    "clip_a": {
                        "recording_file": previous.recording_file,
                        "timeline_start": previous.timeline_start,
                        "timeline_end": previous.timeline_end,
                    },
                    "clip_b": {
                        "recording_file": current.recording_file,
                        "timeline_start": current.timeline_start,
                        "timeline_end": current.timeline_end,
                    },
                })

    return (len(violations) == 0), violations


# --------------------------------------------------
# Human-readable report (Step 8.31/8.33/8.34/8.49)
# --------------------------------------------------

def _ascii_visualization(track_plan, width: int = VISUALIZATION_WIDTH) -> str:
    """
    Compact per-track timeline strip, one character per recording per
    column -- purely a debug aid (Step 8.49), not exact to the pixel.
    """

    if not track_plan.tracks:
        return "(no tracks)"

    start = track_plan.timeline_start
    end = track_plan.timeline_end
    span = (end - start) or 1.0

    labels: dict[str, str] = {}

    def label_for(recording_file: str) -> str:
        if recording_file not in labels:
            labels[recording_file] = LABEL_CHARS[len(labels) % len(LABEL_CHARS)]
        return labels[recording_file]

    prefix_width = len(f"TRACK {len(track_plan.tracks) - 1:>2} | ")

    lines = []
    for track in track_plan.tracks:
        row = [" "] * width
        for clip in track.clips:
            start_col = int((clip.timeline_start - start) / span * width)
            end_col = int((clip.timeline_end - start) / span * width)
            start_col = max(0, min(width - 1, start_col))
            end_col = max(start_col + 1, min(width, end_col))
            ch = label_for(clip.recording_file)
            for col in range(start_col, end_col):
                row[col] = ch
        lines.append(f"TRACK {track.track_index:>2} | {''.join(row)}")

    lines.append(" " * prefix_width + "+" + "-" * (width - 1) + ">")
    end_label = f"{end:.0f}"
    tick_line = f"{start:.0f}" + " " * (width - len(f"{start:.0f}") - len(end_label)) + end_label
    lines.append(" " * prefix_width + tick_line)

    lines.append("")
    lines.append("Legend: " + ", ".join(f"{ch} = {rec}" for rec, ch in labels.items()))

    return "\n".join(lines)


def _format_report(track_plan, clips, overlap_regions: int) -> str:

    lines: list[str] = []

    lines.append("=" * 60)
    lines.append("TRACK ASSIGNMENT")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"TOTAL CLIPS    : {len(clips)}")
    lines.append(f"TOTAL TRACKS   : {len(track_plan.tracks)}")
    lines.append(f"OVERLAP GROUPS : {overlap_regions}")
    lines.append("=" * 60)
    lines.append("")

    for track in track_plan.tracks:

        lines.append(f"TRACK {track.track_index}")
        lines.append("-" * 60)

        for clip in track.clips:
            lines.append(
                f"[ {clip.timeline_start:>8.3f} -> {clip.timeline_end:>8.3f} ] "
                f"{clip.recording_file}  (source "
                f"{clip.source_start:.3f} -> {clip.source_end:.3f}, "
                f"reason={clip.reason})"
            )

        track_duration = sum(c.timeline_duration for c in track.clips)
        lines.append("")
        lines.append(f"    clips    = {len(track.clips)}")
        lines.append(f"    duration = {track_duration:.3f}s")
        lines.append("")

    lines.append("=" * 60)
    lines.append("TIMELINE VISUALIZATION")
    lines.append("=" * 60)
    lines.append("")
    lines.append(_ascii_visualization(track_plan))
    lines.append("")

    return "\n".join(lines)


# --------------------------------------------------
# Driver
# --------------------------------------------------

def build():

    with open(TIMELINE_PLAN, "rb") as f:
        timeline_plan = pickle.load(f)

    clips = timeline_plan.clips

    track_plan = assign_tracks(clips)

    # -----------------------------------
    # Production artifacts
    # -----------------------------------

    Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(DEBUG_JSON).parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "wb") as f:
        pickle.dump(track_plan, f)

    with open(OUTPUT_JSON, "w", encoding="utf8") as f:
        json.dump(asdict(track_plan), f, indent=4, ensure_ascii=False)

    # -----------------------------------
    # Debug statistics + independent validation (Step 8.47)
    # -----------------------------------

    max_simultaneous = maximum_simultaneous_clips(clips)
    overlap_regions = count_overlap_regions(clips)
    valid, violations = _check_overlaps(track_plan)

    debug_payload = {
        "timeline_start": track_plan.timeline_start,
        "timeline_end": track_plan.timeline_end,
        "total_tracks": len(track_plan.tracks),

        "statistics": {
            "clip_count": len(clips),
            "maximum_simultaneous_clips": max_simultaneous,
            "track_count": len(track_plan.tracks),
            "unassigned_clips": 0,
            "overlap_regions": overlap_regions,
        },

        "tracks": [
            {
                "track_index": track.track_index,
                "clip_count": len(track.clips),
                "duration": round(
                    sum(c.timeline_duration for c in track.clips), 3
                ),
            }
            for track in track_plan.tracks
        ],

        "validation": {
            "overlapping_clips": violations,
            "valid": valid,
            # For a correct greedy interval partitioner this should
            # read "==" -- "<" would mean a real bug, ">" would mean
            # unnecessary track fragmentation (Step 8.37).
            "minimum_track_invariant": (
                "=="
                if len(track_plan.tracks) == max_simultaneous
                else ("<" if len(track_plan.tracks) < max_simultaneous else ">")
            ),
        },
    }

    with open(DEBUG_JSON, "w", encoding="utf8") as f:
        json.dump(debug_payload, f, indent=4, ensure_ascii=False)

    report = _format_report(track_plan, clips, overlap_regions)

    with open(DEBUG_REPORT, "w", encoding="utf8") as f:
        f.write(report)

    # -----------------------------------
    # Console summary
    # -----------------------------------

    print()
    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Clips                      : {len(clips)}")
    print(f"Tracks used                : {len(track_plan.tracks)}")
    print(f"Maximum simultaneous clips : {max_simultaneous}")
    print(f"Overlap groups             : {overlap_regions}")
    print(f"Invariant (tracks vs max)  : {debug_payload['validation']['minimum_track_invariant']}")
    print(f"Valid (no in-track overlap): {valid}")

    if not valid:
        print()
        print("*** OVERLAP VIOLATIONS FOUND -- see debug JSON for detail ***")
        for v in violations:
            print(f"  Track {v['track_index']}: {v['clip_a']} overlaps {v['clip_b']}")

    print()
    print(f"Track plan     : {OUTPUT}")
    print(f"Track plan JSON: {OUTPUT_JSON}")
    print(f"Debug JSON     : {DEBUG_JSON}")
    print(f"Debug report   : {DEBUG_REPORT}")
    print("=" * 80)


if __name__ == "__main__":
    build()