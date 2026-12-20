"""
run_refined_export.py

Standalone, reference-only second export: applies an editor's saved
overlap-conflict decisions (web/app.py's /conflicts panel) on top of the
same ChainResult run_chain_timeline.py builds, then writes a new,
separate OTIO/FCPXML pair -- never touching run_chain_timeline's own
Exports/chain_timeline.* files.

USAGE:
    python run_refined_export.py [--conflict-decisions FILE] [run_chain_timeline flags]

Never gates or is gated by run_chain_timeline.py; every decision it
applies was made by a human through the /conflicts panel.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import opentimelineio as otio

import run_chain_timeline as rct
from engine.conflict_groups import group_conflicts
from engine.conflict_resolution import apply_conflict_decisions
from engine.otio_export import build_otio_timeline_result, write_xmeml
from engine.timeline_export import build_export_plan
from utils import chain_assembly as ca
from utils.conflict_decisions_file import load_conflict_decisions
from utils.models import TimelineExportSettings
from utils.phase1_inputs import SEGMENT_ALIGNMENTS_PATH, load_by_id

REFINED_OTIO_NAME = "refined_chain_timeline.otio"
REFINED_XMEML_NAME = "refined_chain_timeline.fcpxml"
DEFAULT_CONFLICT_DECISIONS_PATH = Path("Data/conflict_decisions.json")


def _parse_conflict_decisions_path(argv: Optional[Sequence[str]]) -> Path:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--conflict-decisions", type=Path, default=DEFAULT_CONFLICT_DECISIONS_PATH)
    ns, _ = p.parse_known_args(argv)
    return ns.conflict_decisions


def _write_refined_exports(
    timeline: otio.schema.Timeline, out_dir: Path
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    otio_path = out_dir / REFINED_OTIO_NAME
    xmeml_path = out_dir / REFINED_XMEML_NAME
    otio_temp = otio_path.with_name(otio_path.name + ".tmp")
    xmeml_temp = xmeml_path.with_name(xmeml_path.name + ".tmp")
    try:
        otio.adapters.write_to_file(timeline, str(otio_temp), adapter_name=rct.OTIO_ADAPTER)
        write_xmeml(timeline, str(xmeml_temp))
        os.replace(otio_temp, otio_path)
        os.replace(xmeml_temp, xmeml_path)
    except BaseException:
        for temp in (otio_temp, xmeml_temp):
            temp.unlink(missing_ok=True)
        raise
    return otio_path, xmeml_path


def _strip_conflict_decisions_flag(argv: Sequence[str]) -> list[str]:
    stripped = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--conflict-decisions":
            skip_next = True
            continue
        if arg.startswith("--conflict-decisions="):
            continue
        stripped.append(arg)
    return stripped


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(argv) if argv is not None else sys.argv[1:]
    conflict_decisions_path = _parse_conflict_decisions_path(argv)
    options = rct.parse_args(_strip_conflict_decisions_flag(argv))

    loaded = rct.load_data()
    outputs = rct.build_outputs(options, loaded)

    segment_alignments = list(load_by_id(SEGMENT_ALIGNMENTS_PATH, "segment_id").values())
    groups = group_conflicts(segment_alignments, loaded.master_word_count)
    decisions = load_conflict_decisions(conflict_decisions_path)
    revised_clips = apply_conflict_decisions(
        outputs.result.clips, groups, decisions, loaded.anchors
    )

    names = [r.recording_file for r in loaded.recordings]
    ranks = ca.order_ranks(names, loaded.creation_times)
    exportable, _zero_length = ca.split_zero_length(outputs.result.unknown_clips)
    plan = ca.assign_chain_tracks(revised_clips, exportable, ranks)
    export = build_export_plan(
        plan, TimelineExportSettings(fps=options.fps, timeline_name="Refined Chain Timeline")
    )
    otio_result = build_otio_timeline_result(export)

    _write_refined_exports(otio_result.otio_timeline, options.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
