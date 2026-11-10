"""Shared Phase 1 loaders: run_phase1 re-exports them, nothing else changes."""

import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import run_phase1
from utils import phase1_inputs
from utils.models import Recording


def test_run_phase1_reexports_the_same_objects():
    assert run_phase1._load_by_id is phase1_inputs.load_by_id
    assert run_phase1._build_inputs is phase1_inputs.build_inputs
    for name in (
        "SEGMENT_ALIGNMENTS_PATH",
        "SEGMENT_METADATA_PATH",
        "ALIGNMENTS_PATH",
        "RAW_RESULTS_DIR",
    ):
        assert getattr(run_phase1, name) == getattr(phase1_inputs, name)


def test_load_by_id_indexes_pickled_items_by_field(tmp_path):
    items = [SimpleNamespace(id=3, tag="a"), SimpleNamespace(id=7, tag="b")]
    path = tmp_path / "items.pkl"
    path.write_bytes(pickle.dumps(items))

    result = phase1_inputs.load_by_id(path, "id")

    assert set(result) == {3, 7}
    assert result[7].tag == "b"


def test_build_inputs_wraps_each_recording(tmp_path, monkeypatch):
    for const in ("SEGMENT_ALIGNMENTS_PATH", "ALIGNMENTS_PATH", "SEGMENT_METADATA_PATH"):
        path = tmp_path / f"{const}.pkl"
        path.write_bytes(pickle.dumps([]))
        monkeypatch.setattr(phase1_inputs, const, path)
    recording = Recording(recording_file="take1.m4a", segments=[], duration=1.0)

    inputs = phase1_inputs.build_inputs([recording], {})

    assert len(inputs) == 1
    assert inputs[0].recording is recording
    assert inputs[0].recording.recording_file == "take1.m4a"
    assert inputs[0].anchors == ()
    assert inputs[0].recording_alignment is None


def test_importing_loaders_does_not_import_the_runner():
    code = (
        "import sys, utils.phase1_inputs; "
        "sys.exit(1 if 'run_phase1' in sys.modules else 0)"
    )
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run([sys.executable, "-c", code], cwd=root)
    assert result.returncode == 0
