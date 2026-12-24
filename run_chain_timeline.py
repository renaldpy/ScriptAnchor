"""
run_chain_timeline.py

Chain timeline: place every recording whole, in script order, by shared
words (takes) and butt-joins (continuations), then export it for editing
software and write a review report (docs/design.md sections 2, 5, 6).

USAGE:
    python run_chain_timeline.py [--fps 24] [--format otio|xmeml|both]
        [--markers] [--tighten-pause SECONDS] [--decisions FILE]
        [--previous-run FILE] [--out-dir Exports] [--debug-dir Meta/Debug]
        [--allow-fallback-durations]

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

Writes are all-or-nothing per run: every output goes to "<name>.tmp" in its
own directory first, and only when all temps are written are they moved into
place with os.replace. On failure the temps are removed and earlier outputs
stay as they were (an os.replace failing midway can still leave the files
moved so far; the remaining temps are removed).

Recording order matters: it comes from the audio files' creation times, and
it decides which take is the alignment reference. It therefore changes take
positions (see utils/chain_assembly.py). The report's NOTES block says so,
and also counts recordings whose duration looks like the loader's ffprobe
fallback (last word end), which would export a clip shorter than its file.
Creation time is st_birthtime when the platform has it, else st_ctime on
Windows (where it is the creation time); elsewhere every file gets 0.0, so
the order falls back to the file name, and NOTES says so.

A recording of length <= 0 stays in the report as unknown but is left out of
the export (NOTES: "zero-length file, not exported").
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from engine.chain_report import format_report, likely_best_take
from engine.chain_timeline import ChainResult, ChainSettings, build_chain_timeline
import opentimelineio as otio

from engine.otio_export import build_otio_timeline_result, write_xmeml
from engine.recording_evidence import RecordingEvidence, SegmentEvidence
from engine.recording_loader import load_all_recordings
from engine.timeline_export import build_export_plan
from utils import chain_assembly as ca
from utils.decisions_file import load_decisions
from utils.io import probe_duration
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
from utils.project_paths import ProjectPaths

MASTER_DATABASE_PATH = Path("Data/master_database.pkl")
RECORDINGS_DIR = Path("RECORDINGS")
OTIO_NAME = "Chain_Aligned_Audio.otio"
XMEML_NAME = "Chain_Aligned_Audio_Premiere.xml"
REPORT_NAME = "chain_report.txt"
STARTS_NAME = "chain_starts.json"
WORD_COVERAGE_NAME = "chain_word_coverage.json"
TIMELINE_NAME = "Chain Aligned Audio"
DEFAULT_FPS = 24.0
FORMATS = ("otio", "xmeml", "both")
EXIT_FAILED = 1
PROBE_ATTEMPTS = 3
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
    allow_fallback_durations: bool = False


@dataclass(frozen=True)
class LoadedData:
    recordings: tuple[Recording, ...]
    segments: dict[str, tuple[SegmentEvidence, ...]]
    sentence_ranges: tuple[tuple[int, int], ...]
    anchors: dict[str, tuple]
    creation_times: dict[str, float]
    master_word_count: int
    creation_time_available: bool = True


@dataclass(frozen=True)
class ChainOutputs:
    result: ChainResult
    evidence: dict[str, RecordingEvidence]
    plan: MultitrackTimelinePlan
    otio_result: OtioBuildResult
    report_text: str
    starts: dict[str, float]
    word_coverage: list[dict[str, object]]
    notes: tuple[str, ...] = ()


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
    p.add_argument("--allow-fallback-durations", action="store_true",
                   help="export even when ffprobe cannot confirm a file's length "
                        "(clips may be shorter than their files)")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> RunOptions:
    """Parse the CLI; bad values exit with status 2 and a message on stderr."""
    ns = _parser().parse_args(argv)
    return RunOptions(ns.fps, ns.fmt, ns.markers, ns.tighten_pause,
                      ns.decisions, ns.previous_run, ns.out_dir, ns.debug_dir,
                      ns.allow_fallback_durations)


def output_paths(options: RunOptions) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if options.fmt in ("otio", "both"):
        paths["otio"] = options.out_dir / OTIO_NAME
    if options.fmt in ("xmeml", "both"):
        paths["xmeml"] = options.out_dir / XMEML_NAME
    paths["report"] = options.debug_dir / REPORT_NAME
    paths["starts"] = options.debug_dir / STARTS_NAME
    paths["word_coverage"] = options.debug_dir / WORD_COVERAGE_NAME
    return paths


# ------------------------------------------------------------------ loading


def validate_inputs(paths: Optional[ProjectPaths] = None) -> None:
    """paths=None (the default) checks the module-level *_PATH constants
    above, unchanged from before this parameter existed."""
    if paths is None:
        required = (SEGMENT_ALIGNMENTS_PATH, SEGMENT_METADATA_PATH, ALIGNMENTS_PATH,
                    MASTER_DATABASE_PATH, RAW_RESULTS_DIR)
    else:
        required = (paths.segment_alignments_path, paths.segment_metadata_path,
                    paths.alignments_path, paths.master_database_path,
                    paths.raw_results_dir)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required chain timeline input(s) missing:\n"
            + "\n".join(f"  - {path}" for path in missing)
        )


def load_master_facts(
    path: Path = MASTER_DATABASE_PATH,
) -> tuple[tuple[tuple[int, int], ...], int]:
    """(MasterDatabase.sentence_ranges as (first, last) pairs, word_count)."""
    with open(path, "rb") as handle:
        database = pickle.load(handle)
    ranges = tuple((int(a), int(b)) for a, b in database.sentence_ranges)
    return ranges, int(database.word_count)


def creation_time_available() -> bool:
    """True when file creation times can be read on this platform."""
    return hasattr(os.stat_result, "st_birthtime") or sys.platform == "win32"


def _creation_time(recording_file: str, recordings_dir: Optional[Path] = None) -> float:
    """st_birthtime, else st_ctime on Windows, else 0.0 (name order).

    recordings_dir=None (the default) reads RECORDINGS_DIR above, unchanged
    from before this parameter existed.
    """
    recordings_dir = recordings_dir if recordings_dir is not None else RECORDINGS_DIR
    try:
        stat = os.stat(recordings_dir / ca.bare_name(recording_file))
    except OSError:
        return 0.0
    birth = getattr(stat, "st_birthtime", None)
    if birth is not None:
        return birth
    if sys.platform == "win32":
        return stat.st_ctime
    return 0.0


def load_data(paths: Optional[ProjectPaths] = None) -> LoadedData:
    """Read every input once; no writing.

    paths=None (the default) reads the same locations as before this
    parameter existed, all relative to the current working directory.
    Pass a ProjectPaths to read a different project's directory without
    chdir — see run().
    """
    validate_inputs(paths)
    raw_results_dir = paths.raw_results_dir if paths else RAW_RESULTS_DIR
    segment_alignments_path = (
        paths.segment_alignments_path if paths else SEGMENT_ALIGNMENTS_PATH
    )
    alignments_path = paths.alignments_path if paths else ALIGNMENTS_PATH
    master_database_path = paths.master_database_path if paths else MASTER_DATABASE_PATH
    recordings_dir = paths.recordings_dir if paths else RECORDINGS_DIR

    recordings = tuple(load_all_recordings(str(raw_results_dir)))
    segment_alignments = load_by_id(segment_alignments_path, "segment_id")
    alignments = load_by_id(alignments_path, "segment_id")
    segments = {
        r.recording_file: ca.build_segment_evidence(r, segment_alignments, alignments)
        for r in recordings
    }
    anchors = {i.recording.recording_file: tuple(i.anchors)
               for i in build_inputs(list(recordings), {}, paths=paths)}
    sentence_ranges, word_count = load_master_facts(master_database_path)
    return LoadedData(
        recordings=recordings,
        segments=segments,
        sentence_ranges=sentence_ranges,
        anchors=anchors,
        creation_times={r.recording_file: _creation_time(r.recording_file, recordings_dir)
                        for r in recordings},
        master_word_count=word_count,
        creation_time_available=creation_time_available(),
    )


def load_previous_run(path: Path) -> dict[str, float]:
    """--previous-run file: JSON object, bare name -> finite start seconds."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise FileNotFoundError(f"previous-run file not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"previous-run file {path} could not be read: {exc}") from exc

    def reject_constant(name: str) -> float:
        raise ValueError(f"previous-run file {path}: {name} is not a number")

    try:
        data = json.loads(text, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"previous-run file {path} is not valid JSON: {exc}") from exc
    except RecursionError:
        raise ValueError(f"previous-run file {path} is nested too deeply") from None
    return ca.parse_previous_run(data, str(path))


def _load_decision_file(path: Path, table: dict[str, str]) -> dict[str, Decision]:
    """load_decisions with errors that name the file exactly once."""
    try:
        return load_decisions(path, set(table))
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"decisions file {path} could not be read: {exc}") from exc
    except ValueError as exc:
        if str(path) in str(exc):
            raise
        raise ValueError(f"decisions file {path}: {exc}") from exc


def _human_inputs(
    options: RunOptions, table: dict[str, str], word_count: int
) -> tuple[dict[str, Decision], Optional[dict[str, float]], tuple[str, ...]]:
    """(decisions, previous starts) in full names, plus unknown previous names.

    Everything is validated here, before anything is written.
    """
    decisions: dict[str, Decision] = {}
    if options.decisions is not None:
        loaded = _load_decision_file(options.decisions, table)
        try:
            ca.check_decision_ranges(loaded, word_count)
        except ValueError as exc:
            raise ValueError(f"decisions file {options.decisions}: {exc}") from exc
        decisions = ca.to_full_keys(loaded, table)
    previous, unknown = None, ()
    if options.previous_run is not None:
        bare = load_previous_run(options.previous_run)
        unknown = tuple(sorted(n for n in bare if n not in table))
        previous = ca.to_full_keys(bare, table)
    return decisions, previous, unknown


# ------------------------------------------------------------------ durations


def _reprobe(recording: Recording) -> Optional[float]:
    """Real duration via ffprobe, up to PROBE_ATTEMPTS tries; None if all fail."""
    for _ in range(PROBE_ATTEMPTS):
        probed = probe_duration(recording.recording_file)
        if probed is not None:
            return probed
    return None


def resolve_durations(
    options: RunOptions, data: LoadedData
) -> tuple[LoadedData, tuple[str, ...]]:
    """Re-probe fallback-looking durations (D1); (corrected data, re-probed names).

    A recording whose duration equals its last word end probably got the
    loader's fallback (ffprobe failed). A successful re-probe replaces the
    duration for this run. If any stays unconfirmed the run fails with
    ValueError, unless --allow-fallback-durations is given.
    """
    flagged = [r for r in data.recordings if ca.has_fallback_duration(r)]
    probed = {r.recording_file: _reprobe(r) for r in flagged}
    fixed = {name: value for name, value in probed.items() if value is not None}
    failed = [ca.bare_name(n) for n, value in probed.items() if value is None]
    if failed and not options.allow_fallback_durations:
        raise ValueError(ca.fallback_failure_message(failed, len(data.recordings)))
    corrected = dataclasses.replace(
        data, recordings=ca.with_durations(data.recordings, fixed))
    return corrected, tuple(ca.bare_name(n) for n in fixed)


# ------------------------------------------------------------------ building


def _export_lines(plan: MultitrackTimelinePlan, otio_result: OtioBuildResult,
                  options: RunOptions, fallback_count: int) -> list[str]:
    lines = ["", "EXPORT",
             f"  timeline end: {plan.timeline_end:.3f} s",
             f"  tracks: {len(plan.tracks)}"]
    lines += [f"    track {t.track_index}: {len(t.clips)} clips" for t in plan.tracks]
    lines += [f"  clips written: {otio_result.clips_written}",
              f"  clips skipped: {otio_result.clips_skipped}",
              f"  missing media: {', '.join(otio_result.missing_media) or 'none'}",
              f"  {ca.FALLBACK_LABEL}: {fallback_count} (see NOTES)",
              f"  fps: {options.fps:g}",
              f"  markers: {'on' if options.markers else 'off'}"]
    return lines


def _notes_block(notes: Sequence[str]) -> str:
    return "NOTES\n" + "".join(f"  {line}\n" for line in notes) + "\n"


def _export(
    options: RunOptions, result: ChainResult, metadata: dict[str, dict[str, object]],
    ranks: dict[str, int],
) -> tuple[MultitrackTimelinePlan, OtioBuildResult, tuple[str, ...]]:
    """(plan, OTIO result, bare names of zero-length files left out of both)."""
    exportable, zero_length = ca.split_zero_length(result.unknown_clips)
    plan = ca.assign_chain_tracks(result.clips, exportable, ranks)
    export = build_export_plan(
        plan, TimelineExportSettings(fps=options.fps, timeline_name=TIMELINE_NAME))
    kept = {c.recording_file for c in (*result.clips, *exportable)}
    otio_result = build_otio_timeline_result(
        export,
        markers=result.breaks if options.markers else (),
        clip_metadata={k: v for k, v in metadata.items() if k in kept},
    )
    return plan, otio_result, zero_length


def _word_coverage(result: ChainResult) -> list[dict[str, object]]:
    """Per-recording master-script word spans, for the dashboard's
    word-coverage highlighting. Informational only -- mirrors
    AudioClipPlan.master_first_word/master_last_word, never cut
    boundaries. Skips clips with no master-word provenance."""
    covered = [
        {
            "recording_file": clip.recording_file,
            "master_first_word": clip.master_first_word,
            "master_last_word": clip.master_last_word,
            "confidence": clip.confidence,
            "source_start": clip.source_start,
            "source_end": clip.source_end,
        }
        for clip in result.clips
        if clip.master_first_word is not None and clip.master_last_word is not None
    ]
    covered.sort(key=lambda entry: entry["master_first_word"])
    return covered


def build_outputs(options: RunOptions, data: LoadedData) -> ChainOutputs:
    """Everything up to (not including) writing files."""
    table = ca.bare_to_full_map(r.recording_file for r in data.recordings)
    decisions, previous, unknown = _human_inputs(options, table, data.master_word_count)
    data, reprobed = resolve_durations(options, data)
    names = [r.recording_file for r in data.recordings]
    evidence = ca.build_all_evidence(names, data.segments, data.sentence_ranges, decisions)
    ranks = ca.order_ranks(names, data.creation_times)
    inputs = ca.build_chain_inputs(data.recordings, evidence, data.anchors, ranks)
    result = build_chain_timeline(inputs, ChainSettings(tighten_pause=options.tighten_pause))
    ordered = [evidence[n] for n in names]
    best = likely_best_take(result, ca.confidence_by_recording(ordered, data.segments))
    plan, otio_result, zero_length = _export(
        options, result, ca.clip_metadata(result, evidence, best), ranks)
    fallback = ca.possible_fallback_durations(data.recordings)
    notes = ca.build_notes(fallback, unknown, reprobed, zero_length,
                           name_order=not data.creation_time_available)
    report = _notes_block(notes)
    report += format_report(result, ordered, previous_starts=previous, best_takes=best)
    report += "\n".join(_export_lines(plan, otio_result, options, len(fallback))) + "\n"
    return ChainOutputs(result, evidence, plan, otio_result, report,
                        ca.chain_starts(result), _word_coverage(result), notes)


# ------------------------------------------------------------------ writing

OTIO_ADAPTER = "otio_json"  # what write_otio picks for ".otio"; temps end in ".tmp"
TEMP_SUFFIX = ".tmp"


def _write_jobs(outputs: ChainOutputs, options: RunOptions) -> list[tuple[Path, Callable]]:
    """(final path, writer taking the path to write) for every output."""
    paths = output_paths(options)
    timeline = outputs.otio_result.otio_timeline
    starts_text = json.dumps(outputs.starts, indent=2, sort_keys=True) + "\n"
    coverage_text = json.dumps(outputs.word_coverage, indent=2) + "\n"
    jobs: list[tuple[Path, Callable]] = []
    if "otio" in paths:
        jobs.append((paths["otio"], lambda p: otio.adapters.write_to_file(
            timeline, str(p), adapter_name=OTIO_ADAPTER)))
    if "xmeml" in paths:
        jobs.append((paths["xmeml"], lambda p: write_xmeml(timeline, str(p))))
    jobs.append((paths["report"],
                 lambda p: p.write_text(outputs.report_text, encoding="utf-8")))
    jobs.append((paths["starts"], lambda p: p.write_text(starts_text, encoding="utf-8")))
    jobs.append((paths["word_coverage"],
                 lambda p: p.write_text(coverage_text, encoding="utf-8")))
    return jobs


def _remove_quietly(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # cleanup only; the caller re-raises the original error


def write_outputs(outputs: ChainOutputs, options: RunOptions) -> dict[str, Path]:
    """Write all outputs to temps, then move them all into place (module doc)."""
    jobs = _write_jobs(outputs, options)
    temps: list[Path] = []
    try:
        for final, write in jobs:
            final.parent.mkdir(parents=True, exist_ok=True)
            temp = final.with_name(final.name + TEMP_SUFFIX)
            temps.append(temp)
            write(temp)
        for (final, _), temp in zip(jobs, temps):
            os.replace(temp, final)
    except BaseException:
        _remove_quietly(temps)
        raise
    return output_paths(options)


def execute(options: RunOptions, data: Optional[LoadedData] = None,
            paths: Optional[ProjectPaths] = None) -> ChainOutputs:
    """Load (unless given), build, then write.

    A failure while loading or building writes nothing. A failure while
    writing leaves the previous outputs in place and removes the temps.
    paths is forwarded to load_data() and ignored when data is given.
    """
    loaded = data if data is not None else load_data(paths)
    outputs = build_outputs(options, loaded)
    write_outputs(outputs, options)
    return outputs


def _summary(outputs: ChainOutputs, options: RunOptions, seconds: float) -> None:
    result, plan = outputs.result, outputs.plan
    print(f"  Placed {len(result.clips)}, unknown {len(result.unknown_clips)}, "
          f"breaks {len(result.breaks)}, warnings {len(result.warnings)}.")
    print(f"  Tracks {len(plan.tracks)}, timeline end {plan.timeline_end:.3f} s.")
    for note in outputs.notes:
        print(f"  NOTE: {note}")
    for path in output_paths(options).values():
        print(f"  Wrote {path}")
    print(f"  Done in {seconds:.1f} s.")


def run(argv: Optional[Sequence[str]] = None,
        data: Optional[LoadedData] = None,
        paths: Optional[ProjectPaths] = None) -> int:
    """paths overrides where inputs are read from (see load_data()); it
    does not affect --out-dir/--debug-dir, which come from argv/options
    as before. Pass paths to run this project's inputs without chdir —
    the web layer (icm/roadmap/01_web-ui) needs this for concurrent jobs
    across several projects.
    """
    try:
        options = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    began = time.perf_counter()
    print("=" * 80 + "\nCHAIN TIMELINE PIPELINE\n" + "=" * 80)
    try:
        outputs = execute(options, data, paths)
    except (OSError, ValueError) as exc:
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
