"""
Freeze the output of the existing run_phase1 pipeline as a golden baseline.

Re-runs the Phase 1 logic in memory (same calls as run_phase1.run up to
build_phase1_timeline) and writes tests/golden/phase1_baseline.json. Writes
nothing to Exports/, Meta/ or Data/.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "tests" / "golden" / "phase1_baseline.json"
COORD_DECIMALS = 3


def _build_timeline():
    """Run Phase 1 up to build_phase1_timeline, from the repo root."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    previous_cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import run_phase1 as rp
        from engine.recording_loader import load_all_recordings
        from engine.recording_alignment_builder import build_all_recording_alignments
        from engine.phase1_timeline import build_phase1_timeline

        rp.validate_inputs()
        recordings = load_all_recordings(str(rp.RAW_RESULTS_DIR))
        segments = list(rp._load_by_id(rp.SEGMENT_ALIGNMENTS_PATH, "segment_id").values())
        alignments = {
            a.recording_file: a
            for a in build_all_recording_alignments(recordings, segments)
        }
        return build_phase1_timeline(rp._build_inputs(recordings, alignments))
    finally:
        os.chdir(previous_cwd)


def _clips_of(timeline) -> list[dict]:
    clips = []
    for track_index, track in enumerate(timeline.plan.tracks):
        for clip in track.clips:
            clips.append({
                "recording": Path(clip.recording_file.replace("\\", "/")).name,
                "track": track_index,
                "start": round(clip.timeline_start, COORD_DECIMALS),
                "end": round(clip.timeline_end, COORD_DECIMALS),
            })
    return sorted(clips, key=lambda c: (c["track"], c["start"], c["recording"]))


def run_phase1_in_memory() -> list[dict]:
    """One dict per clip: recording, track, start, end (3 decimals)."""
    return _clips_of(_build_timeline())


def main() -> None:
    timeline = _build_timeline()
    clips = _clips_of(timeline)
    baseline = {
        "speaking_rate": round(timeline.speaking_rate.words_per_second, 4),
        "placed": len(timeline.placements),
        "unmatched": len(timeline.unmatched),
        "track_count": len({c["track"] for c in clips}),
        "clip_count": len(clips),
        "clips": clips,
    }
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(baseline, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {BASELINE_PATH}: {len(clips)} clips, rate {baseline['speaking_rate']}")


if __name__ == "__main__":
    main()
