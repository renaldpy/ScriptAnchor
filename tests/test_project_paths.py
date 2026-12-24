"""
Layer 1 (icm/roadmap/01_web-ui): run_phase1.run() and run_chain_timeline's
load_data()/validate_inputs()/_creation_time() accept an optional
ProjectPaths that overrides where inputs are read from, so the web layer
can run a project's pipeline without chdir. paths=None must stay
byte-identical to the pre-Layer-1 behaviour (icm/pipeline/CONTEXT.md:
do not break the existing path) — covered by the existing, unmodified
test suite. This file covers the new paths= plumbing itself.
"""

import pickle
from pathlib import Path

import run_chain_timeline as rct
import run_phase1 as rp
from utils import phase1_inputs
from utils.models import Recording
from utils.project_paths import ProjectPaths


def test_default_matches_the_old_module_constants():
    paths = ProjectPaths.default()
    assert paths.recordings_dir == Path("RECORDINGS")
    assert paths.raw_results_dir == Path("Meta/Raw_Results")
    assert paths.segment_alignments_path == Path("Data/segment_alignments.pkl")
    assert paths.segment_metadata_path == Path("Data/segment_metadata.pkl")
    assert paths.alignments_path == Path("Data/alignment_debug.pkl")
    assert paths.master_database_path == Path("Data/master_database.pkl")
    assert paths.exports_dir == Path("Exports")
    assert paths.debug_dir == Path("Meta/Debug")


def test_default_rooted_elsewhere(tmp_path):
    paths = ProjectPaths.default(tmp_path)
    assert paths.root == tmp_path
    assert paths.recordings_dir == tmp_path / "RECORDINGS"
    assert paths.data_dir == tmp_path / "Data"
    assert paths.master_database_path == tmp_path / "Data" / "master_database.pkl"


def _seed_project(tmp_path: Path) -> ProjectPaths:
    paths = ProjectPaths.default(tmp_path)
    paths.data_dir.mkdir(parents=True)
    paths.raw_results_dir.mkdir(parents=True)
    for file_path in (
        paths.segment_alignments_path,
        paths.alignments_path,
        paths.segment_metadata_path,
    ):
        file_path.write_bytes(pickle.dumps([]))
    return paths


def test_build_inputs_with_explicit_paths_reads_that_project(tmp_path):
    paths = _seed_project(tmp_path)
    recording = Recording(recording_file="take1.m4a", segments=[], duration=1.0)

    inputs = phase1_inputs.build_inputs([recording], {}, paths=paths)

    assert len(inputs) == 1
    assert inputs[0].recording is recording
    assert inputs[0].anchors == ()


def test_build_inputs_paths_none_still_uses_module_constants(monkeypatch, tmp_path):
    # Same case the pre-Layer-1 test already covers (monkeypatching the
    # module globals), proving paths=None did not change that path.
    for const in ("SEGMENT_ALIGNMENTS_PATH", "ALIGNMENTS_PATH", "SEGMENT_METADATA_PATH"):
        path = tmp_path / f"{const}.pkl"
        path.write_bytes(pickle.dumps([]))
        monkeypatch.setattr(phase1_inputs, const, path)
    recording = Recording(recording_file="take1.m4a", segments=[], duration=1.0)

    inputs = phase1_inputs.build_inputs([recording], {})

    assert len(inputs) == 1 and inputs[0].anchors == ()


def test_run_phase1_validate_inputs_checks_the_given_project(tmp_path):
    empty_project = ProjectPaths.default(tmp_path)
    import pytest
    with pytest.raises(FileNotFoundError, match="segment_alignments.pkl"):
        rp.validate_inputs(empty_project)

    seeded = _seed_project(tmp_path / "ok")
    rp.validate_inputs(seeded)  # raw_results_dir now exists too


def test_run_chain_timeline_validate_inputs_checks_the_given_project(tmp_path):
    empty_project = ProjectPaths.default(tmp_path)
    import pytest
    with pytest.raises(FileNotFoundError, match="master_database.pkl"):
        rct.validate_inputs(empty_project)

    seeded = _seed_project(tmp_path / "ok")
    seeded.master_database_path.write_bytes(b"")
    rct.validate_inputs(seeded)


def test_creation_time_honours_recordings_dir_override(tmp_path):
    import os

    media = tmp_path / "clip.m4a"
    media.write_bytes(b"")
    # recordings_dir=None (default) falls back to RECORDINGS_DIR, which
    # does not hold tmp_path's file, so the stat fails and it reports 0.0.
    assert rct._creation_time("clip.m4a") == 0.0

    # An explicit recordings_dir finds the real file; the result matches
    # whatever _creation_time's own platform logic reads from its stat.
    stat = os.stat(media)
    expected = getattr(stat, "st_birthtime", None)
    if expected is None and os.name == "nt":
        expected = stat.st_ctime
    assert expected is not None, "platform has neither st_birthtime nor st_ctime"
    assert rct._creation_time("clip.m4a", tmp_path) == expected
