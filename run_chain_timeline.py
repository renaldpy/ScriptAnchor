"""
run_chain_timeline.py

Chain timeline: place every recording whole, in script order, by shared
words (takes) and butt-joins (continuations), then export it for editing
software and write a review report (docs/design.md sections 2, 5, 6).

USAGE:
    python run_chain_timeline.py [--fps 24] [--format otio|xmeml|both]
        [--markers] [--tighten-pause SECONDS] [--decisions FILE]
        [--previous-run FILE] [--out-dir Exports] [--debug-dir Meta/Debug]

Inputs (read-only):
    Data/segment_alignments.pkl, Data/segment_metadata.pkl,
    Data/alignment_debug.pkl, Data/master_database.pkl,
    Meta/Raw_Results/*.json, RECORDINGS/* (duration and creation time)

Outputs:
    <out-dir>/Chain_Aligned_Audio.otio             (--format otio or both)
    <out-dir>/Chain_Aligned_Audio_Premiere.xml     (--format xmeml or both)
    <debug-dir>/chain_report.txt                   review report
    <debug-dir>/chain_starts.json                  file name -> start seconds

Never writes Exports/Master_Aligned_Audio*. Decisions live in the pure
engine modules; the pure assembly glue is utils/chain_assembly.py. This file
only loads, validates, calls them in order, and writes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from engine.chain_report import format_report, likely_best_take
from engine.chain_timeline import ChainResult, ChainSettings, build_chain_timeline
from engine.otio_export import build_otio_timeline_result, write_otio, write_xmeml
from engine.recording_evidence import RecordingEvidence, SegmentEvidence
from engine.recording_loader import load_all_recordings
from engine.timeline_export import build_export_plan
from utils import chain_assembly as ca
from utils.decisions_file import load_decisions
from utils.models import (
    Decision,
    MultitrackTimelinePlan,
    OtioBuildResult,
    Recording,
    TimelineExportSettings,
)
from utils.phase1_inputs import (
    ALIGNMENTS_PATH,
    RAW_RESULTS_DIR,
    SEGMENT_ALIGNMENTS_PATH,
    SEGMENT_METADATA_PATH,
    build_inputs,
    load_by_id,
)

MASTER_DATABASE_PATH = Path("Data/master_database.pkl")
RECORDINGS_DIR = Path("RECORDINGS")
OTIO_NAME = "Chain_Aligned_Audio.otio"
XMEML_NAME = "Chain_Aligned_Audio_Premiere.xml"
REPORT_NAME = "chain_report.txt"
STARTS_NAME = "chain_starts.json"
TIMELINE_NAME = "Chain Aligned Audio"
DEFAULT_FPS = 24.0
FORMATS = ("otio", "xmeml", "both")
EXIT_FAILED = 1
EXIT_INTERRUPTED = 130


@dataclass(frozen=True)
class RunOptions:
    fps: float
    fmt: str
    markers: bool
    tighten_pause: Optional[float]
    decisions: Optional[Path]
    previous_run: Optional[Path]
    out_dir: Path
    debug_dir: Path


@dataclass(frozen=True)
class LoadedData:
    recordings: tuple[Recording, ...]
    segments: dict[str, tuple[SegmentEvidence, ...]]
    sentence_ranges: tuple[tuple[int, int], ...]
    anchors: dict[str, tuple]
    creation_times: dict[str, float]


@dataclass(frozen=True)
class ChainOutputs:
    result: ChainResult
    evidence: dict[str, RecordingEvidence]
    plan: MultitrackTimelinePlan
    otio_result: OtioBuildResult
    report_text: str
    starts: dict[str, float]


# ------------------------------------------------------------------ arguments


def _finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be finite, got {text!r}")
    return value


def _positive_fps(text: str) -> float:
    value = _finite(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text!r}")
    return value


def _pause(text: str) -> float:
    value = _finite(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text!r}")
    return value


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build the chain timeline export.")
    p.add_argument("--fps", type=_positive_fps, default=DEFAULT_FPS)
    p.add_argument("--format", dest="fmt", choices=FORMATS, default="otio")
    p.add_argument("--markers", action="store_true",
                   help="add a marker at every break (skipped script words)")
    p.add_argument("--tighten-pause", type=_pause, default=None, metavar="SECONDS")
    p.add_argument("--decisions", type=Path, default=None, metavar="FILE")
    p.add_argument("--previous-run", type=Path, default=None, metavar="FILE")
    p.add_argument("--out-dir", type=Path, default=Path("Exports"))
    p.add_argument("--debug-dir", type=Path, default=Path("Meta/Debug"))
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> RunOptions:
    """Parse the CLI; bad values exit with status 2 and a message on stderr."""
    ns = _parser().parse_args(argv)
    return RunOptions(ns.fps, ns.fmt, ns.markers, ns.tighten_pause,
                      ns.decisions, ns.previous_run, ns.out_dir, ns.debug_dir)


def output_paths(options: RunOptions) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if options.fmt in ("otio", "both"):
        paths["otio"] = options.out_dir / OTIO_NAME
    if options.fmt in ("xmeml", "both"):
        paths["xmeml"] = options.out_dir / XMEML_NAME
    paths["report"] = options.debug_dir / REPORT_NAME
    paths["starts"] = options.debug_dir / STARTS_NAME
    return paths


# ------------------------------------------------------------------ loading


def validate_inputs() -> None:
    required = (SEGMENT_ALIGNMENTS_PATH, SEGMENT_METADATA_PATH, ALIGNMENTS_PATH,
                MASTER_DATABASE_PATH, RAW_RESULTS_DIR)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required chain timeline input(s) missing:\n"
            + "\n".join(f"  - {path}" for path in missing)
        )


def load_sentence_ranges(path: Path = MASTER_DATABASE_PATH) -> tuple[tuple[int, int], ...]:
    """MasterDatabase.sentence_ranges (list of (first, last) word pairs)."""
    with open(path, "rb") as handle:
        database = pickle.load(handle)
    return tuple((int(a), int(b)) for a, b in database.sentence_ranges)


def _creation_time(recording_file: str) -> float:
    try:
        return os.stat(RECORDINGS_DIR / ca.bare_name(recording_file)).st_ctime
    except OSError:
        return 0.0


def load_data() -> LoadedData:
    """Read every input once; no writing."""
    validate_inputs()
    recordings = tuple(load_all_recordings(str(RAW_RESULTS_DIR)))
    segment_alignments = load_by_id(SEGMENT_ALIGNMENTS_PATH, "segment_id")
    alignments = load_by_id(ALIGNMENTS_PATH, "segment_id")
    segments = {
        r.recording_file: ca.build_segment_evidence(r, segment_alignments, alignments)
        for r in recordings
    }
    anchors = {i.recording.recording_file: tuple(i.anchors)
               for i in build_inputs(list(recordings), {})}
    return LoadedData(
        recordings=recordings,
        segments=segments,
        sentence_ranges=load_sentence_ranges(),
        anchors=anchors,
        creation_times={r.recording_file: _creation_time(r.recording_file)
                        for r in recordings},
    )


def load_previous_run(path: Path) -> dict[str, float]:
    """--previous-run file: JSON object, bare name -> finite start seconds."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise FileNotFoundError(f"previous-run file not found: {path}") from None

    def reject_constant(name: str) -> float:
        raise ValueError(f"previous-run file {path}: {name} is not a number")

    try:
        data = json.loads(text, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"previous-run file {path} is not valid JSON: {exc}") from exc
    return ca.parse_previous_run(data, str(path))


def _human_inputs(
    options: RunOptions, table: dict[str, str]
) -> tuple[dict[str, Decision], Optional[dict[str, float]]]:
    """Decisions and previous starts translated to full names (fail early)."""
    decisions: dict[str, Decision] = {}
    if options.decisions is not None:
        try:
            loaded = load_decisions(options.decisions, set(table))
        except ValueError as exc:
            raise ValueError(f"decisions file {options.decisions}: {exc}") from exc
        decisions = ca.to_full_keys(loaded, table)
    previous = None
    if options.previous_run is not None:
        previous = ca.to_full_keys(load_previous_run(options.previous_run), table)
    return decisions, previous


# ------------------------------------------------------------------ building


def _export_lines(plan: MultitrackTimelinePlan, otio_result: OtioBuildResult,
                  options: RunOptions) -> list[str]:
    lines = ["", "EXPORT",
             f"  timeline end: {plan.timeline_end:.3f} s",
             f"  tracks: {len(plan.tracks)}"]
    lines += [f"    track {t.track_index}: {len(t.clips)} clips" for t in plan.tracks]
    lines += [f"  clips written: {otio_result.clips_written}",
              f"  clips skipped: {otio_result.clips_skipped}",
              f"  missing media: {', '.join(otio_result.missing_media) or 'none'}",
              f"  fps: {options.fps:g}",
              f"  markers: {'on' if options.markers else 'off'}"]
    return lines


def build_outputs(options: RunOptions, data: LoadedData) -> ChainOutputs:
    """Everything up to (not including) writing files."""
    table = ca.bare_to_full_map(r.recording_file for r in data.recordings)
    decisions, previous = _human_inputs(options, table)
    names = [r.recording_file for r in data.recordings]
    evidence = ca.build_all_evidence(names, data.segments, data.sentence_ranges, decisions)
    ranks = ca.order_ranks(names, data.creation_times)
    inputs = ca.build_chain_inputs(data.recordings, evidence, data.anchors, ranks)
    result = build_chain_timeline(inputs, ChainSettings(tighten_pause=options.tighten_pause))
    plan = ca.assign_chain_tracks(result.clips, result.unknown_clips, ranks)
    export = build_export_plan(
        plan, TimelineExportSettings(fps=options.fps, timeline_name=TIMELINE_NAME))
    ordered = [evidence[n] for n in names]
    best = likely_best_take(result, ca.confidence_by_recording(ordered, data.segments))
    otio_result = build_otio_timeline_result(
        export,
        markers=result.breaks if options.markers else (),
        clip_metadata=ca.clip_metadata(result, evidence, best),
    )
    report = format_report(result, ordered, previous_starts=previous, best_takes=best)
    report += "\n".join(_export_lines(plan, otio_result, options)) + "\n"
    return ChainOutputs(result, evidence, plan, otio_result, report,
                        ca.chain_starts(result))


# ------------------------------------------------------------------ writing


def write_outputs(outputs: ChainOutputs, options: RunOptions) -> dict[str, Path]:
    paths = output_paths(options)
    timeline = outputs.otio_result.otio_timeline
    if "otio" in paths:
        write_otio(timeline, str(paths["otio"]))
    if "xmeml" in paths:
        write_xmeml(timeline, str(paths["xmeml"]))
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    paths["report"].write_text(outputs.report_text, encoding="utf-8")
    paths["starts"].write_text(
        json.dumps(outputs.starts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths


def execute(options: RunOptions, data: Optional[LoadedData] = None) -> ChainOutputs:
    """Load (unless given), build, then write. Nothing is written on failure."""
    loaded = data if data is not None else load_data()
    outputs = build_outputs(options, loaded)
    write_outputs(outputs, options)
    return outputs


def _summary(outputs: ChainOutputs, options: RunOptions, seconds: float) -> None:
    result, plan = outputs.result, outputs.plan
    print(f"  Placed {len(result.clips)}, unknown {len(result.unknown_clips)}, "
          f"breaks {len(result.breaks)}, warnings {len(result.warnings)}.")
    print(f"  Tracks {len(plan.tracks)}, timeline end {plan.timeline_end:.3f} s.")
    for path in output_paths(options).values():
        print(f"  Wrote {path}")
    print(f"  Done in {seconds:.1f} s.")


def run(argv: Optional[Sequence[str]] = None,
        data: Optional[LoadedData] = None) -> int:
    try:
        options = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    began = time.perf_counter()
    print("=" * 80 + "\nCHAIN TIMELINE PIPELINE\n" + "=" * 80)
    try:
        outputs = execute(options, data)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nCHAIN TIMELINE FAILED\n{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED
    _summary(outputs, options, time.perf_counter() - began)
    return 0


def main() -> None:
    try:
        code = run()
    except KeyboardInterrupt:
        print("\nChain timeline interrupted by user.", file=sys.stderr)
        raise SystemExit(EXIT_INTERRUPTED)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
