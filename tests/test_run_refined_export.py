"""
run_refined_export.py is almost entirely a reuse of already-tested pieces
(run_chain_timeline's load/build seam, Tasks 1-4's conflict functions, the
existing export/write machinery) -- there is no FastAPI-style harness for
exercising it end-to-end against synthetic data, since load_data() reads
from run_chain_timeline's own hardcoded module paths rather than anything
this CLI parameterizes. The two genuinely new pieces -- argument parsing
for --conflict-decisions and the atomic write of the two refined export
files -- are what these tests cover directly; the full main() was instead
verified manually against the real project (see the ledger's Task 7 entry).
"""

from pathlib import Path

import opentimelineio as otio

from run_refined_export import _parse_conflict_decisions_path, _write_refined_exports


def test_parse_conflict_decisions_path_defaults_to_data_conflict_decisions():
    path = _parse_conflict_decisions_path([])
    assert path == Path("Data/conflict_decisions.json")


def test_parse_conflict_decisions_path_honors_override():
    path = _parse_conflict_decisions_path(["--conflict-decisions", "custom.json"])
    assert str(path) == "custom.json"


def test_write_refined_exports_writes_new_files_without_touching_others(tmp_path):
    out_dir = tmp_path / "Exports"
    out_dir.mkdir()
    original = out_dir / "chain_timeline.otio"
    original.write_text("placeholder")

    timeline = otio.schema.Timeline(name="Refined Chain Timeline")
    otio_path, fcpxml_path = _write_refined_exports(timeline, out_dir)

    assert original.read_text() == "placeholder"
    assert otio_path == out_dir / "refined_chain_timeline.otio"
    assert otio_path.exists()
    assert fcpxml_path == out_dir / "refined_chain_timeline.fcpxml"
