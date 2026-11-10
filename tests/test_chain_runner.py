"""Tests for run_chain_timeline.py (Task 15).

CLI/argument tests need no data. Real-data tests need the local Data/ and
Meta/ inputs and skip when they are absent; they always write to tmp dirs.
"""

import json
import os
from pathlib import Path

import opentimelineio as otio
import pytest

import run_chain_timeline as rct

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_INPUTS = [
    ROOT / "Data" / "segment_alignments.pkl",
    ROOT / "Data" / "segment_metadata.pkl",
    ROOT / "Data" / "alignment_debug.pkl",
    ROOT / "Data" / "master_database.pkl",
    ROOT / "Meta" / "Raw_Results",
]
PHASE1_OUTPUTS = [
    ROOT / "Exports" / "Master_Aligned_Audio.otio",
    ROOT / "Exports" / "Master_Aligned_Audio_Premiere.xml",
    ROOT / "Meta" / "Debug" / "phase1_report.txt",
    ROOT / "Data" / "segment_alignments.pkl",
    ROOT / "Data" / "segment_metadata.pkl",
    ROOT / "Data" / "alignment_debug.pkl",
]
EXPECTED_RECORDINGS = 134


def _dirs(tmp: Path) -> tuple[Path, Path]:
    return tmp / "out", tmp / "dbg"


def _argv(tmp: Path, *extra: str) -> list[str]:
    out, dbg = _dirs(tmp)
    return ["--out-dir", str(out), "--debug-dir", str(dbg), *extra]


def _written(tmp: Path) -> list[Path]:
    return [p for d in _dirs(tmp) if d.exists() for p in d.rglob("*")]


# ------------------------------------------------------------ CLI (no data)


def test_defaults():
    opts = rct.parse_args([])
    assert opts.fps == 24.0 and opts.fmt == "otio" and opts.markers is False
    assert opts.tighten_pause is None and opts.decisions is None
    assert opts.previous_run is None
    assert opts.out_dir == Path("Exports") and opts.debug_dir == Path("Meta/Debug")


@pytest.mark.parametrize("argv", [
    ["--fps", "0"], ["--fps", "-24"], ["--fps", "nan"], ["--fps", "inf"],
    ["--fps", "abc"], ["--tighten-pause", "-0.1"], ["--tighten-pause", "nan"],
    ["--format", "drt"],
])
def test_bad_numeric_args_fail_before_anything_runs(argv, tmp_path, capsys):
    code = rct.run(_argv(tmp_path, *argv))
    assert code != 0
    assert capsys.readouterr().err.strip()
    assert _written(tmp_path) == []


def test_output_paths_follow_dirs_and_format(tmp_path):
    opts = rct.parse_args(_argv(tmp_path, "--format", "both"))
    out, dbg = _dirs(tmp_path)
    assert rct.output_paths(opts) == {
        "otio": out / "Chain_Aligned_Audio.otio",
        "xmeml": out / "Chain_Aligned_Audio_Premiere.xml",
        "report": dbg / "chain_report.txt",
        "starts": dbg / "chain_starts.json",
    }
    only_xml = rct.output_paths(rct.parse_args(_argv(tmp_path, "--format", "xmeml")))
    assert "otio" not in only_xml and "xmeml" in only_xml
    only_otio = rct.output_paths(rct.parse_args(_argv(tmp_path)))
    assert "xmeml" not in only_otio and "otio" in only_otio
    for paths in (only_xml, only_otio):
        assert all("Master_Aligned_Audio" not in str(p) for p in paths.values())


def test_load_previous_run_errors(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        rct.load_previous_run(bad_json)
    with pytest.raises(FileNotFoundError, match="missing.json"):
        rct.load_previous_run(tmp_path / "missing.json")
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"a.m4a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="nan.json"):
        rct.load_previous_run(nan_file)
    good = tmp_path / "good.json"
    good.write_text('{"a.m4a": 1.5}', encoding="utf-8")
    assert rct.load_previous_run(good) == {"a.m4a": 1.5}


# ------------------------------------------------------------ real data


def _need_real_data() -> None:
    missing = [str(p) for p in REQUIRED_INPUTS if not p.exists()]
    if missing:
        pytest.skip(f"real chain inputs not available locally: {missing}")


@pytest.fixture(scope="module")
def data():
    _need_real_data()
    previous = os.getcwd()
    os.chdir(ROOT)
    try:
        yield rct.load_data()
    finally:
        os.chdir(previous)


@pytest.fixture()
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.fixture(scope="module")
def first_run(data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("chain_first")
    previous = os.getcwd()
    os.chdir(ROOT)
    try:
        opts = rct.parse_args(_argv(tmp, "--markers", "--format", "both"))
        outputs = rct.execute(opts, data)
    finally:
        os.chdir(previous)
    return tmp, opts, outputs


def _names(outputs) -> list[str]:
    return [c.recording_file for c in (*outputs.result.clips, *outputs.result.unknown_clips)]


def _short(full: str) -> str:
    return Path(full.replace("\\", "/")).stem.replace("New Recording ", "")


def test_every_recording_is_clip_or_listed_unknown(data, first_run):
    _, _, outputs = first_run
    names = _names(outputs)
    expected = {r.recording_file for r in data.recordings}
    assert len(expected) == EXPECTED_RECORDINGS
    assert len(names) == len(set(names)) == EXPECTED_RECORDINGS
    assert set(names) == expected
    listed = [e.recording_file for e in outputs.result.unknown_entries]
    assert listed == [c.recording_file for c in outputs.result.unknown_clips]


def test_all_outputs_written_in_given_dirs(first_run):
    tmp, opts, _ = first_run
    for path in rct.output_paths(opts).values():
        assert path.exists() and path.stat().st_size > 0
        assert tmp in path.parents


def test_runs_twice_identical_output(data, first_run, tmp_path, at_root):
    tmp, _, _ = first_run
    assert rct.run(_argv(tmp_path, "--markers", "--format", "both")) == 0
    out, dbg = _dirs(tmp_path)
    first_out, first_dbg = _dirs(tmp)
    for name in ("Chain_Aligned_Audio.otio", "Chain_Aligned_Audio_Premiere.xml"):
        assert (out / name).read_bytes() == (first_out / name).read_bytes()
    for name in ("chain_starts.json", "chain_report.txt"):
        assert (dbg / name).read_bytes() == (first_dbg / name).read_bytes()


def test_whole_files_only(data, first_run):
    _, opts, outputs = first_run
    durations = {r.recording_file: r.duration for r in data.recordings}
    clips = [c for t in outputs.plan.tracks for c in t.clips]
    assert len(clips) == EXPECTED_RECORDINGS
    for clip in clips:
        assert clip.source_start == 0.0
        assert clip.source_end == durations[clip.recording_file]
    timeline = otio.adapters.read_from_file(str(rct.output_paths(opts)["otio"]))
    otio_clips = list(timeline.find_clips())
    assert len(otio_clips) == EXPECTED_RECORDINGS
    by_bare = {Path(k.replace("\\", "/")).name: v for k, v in durations.items()}
    for clip in otio_clips:
        assert clip.source_range.start_time.value == 0
        frames = clip.source_range.duration.value
        assert abs(frames - by_bare[clip.name] * opts.fps) <= 1


def test_does_not_touch_phase1_outputs(data, tmp_path, at_root):
    def stamp():
        return {p: (p.stat().st_mtime_ns, p.stat().st_size)
                for p in PHASE1_OUTPUTS if p.exists()}
    before = stamp()
    assert rct.run(_argv(tmp_path, "--format", "both"), data=data) == 0
    assert stamp() == before
    assert not list(tmp_path.rglob("Master_Aligned_Audio*"))


@pytest.mark.parametrize("content", [
    '{"Not A Recording.m4a": "unknown"}',
    '{"New Recording 245.m4a": {"first_word": -1}}',
    '{"New Recording 245.m4a": "maybe"}',
    "[1, 2]",
    "{broken",
])
def test_bad_decisions_file_fails_before_writing(data, tmp_path, at_root, capsys, content):
    bad = tmp_path / "decisions.json"
    bad.write_text(content, encoding="utf-8")
    code = rct.run(_argv(tmp_path, "--decisions", str(bad)), data=data)
    assert code != 0
    assert "decisions" in capsys.readouterr().err
    assert _written(tmp_path) == []


def test_missing_decisions_file_fails_before_writing(data, tmp_path, at_root, capsys):
    code = rct.run(_argv(tmp_path, "--decisions", str(tmp_path / "nope.json")), data=data)
    assert code != 0 and "nope.json" in capsys.readouterr().err
    assert _written(tmp_path) == []


@pytest.mark.parametrize("content", ['["a"]', '{"New Recording 245.m4a": "x"}', "{oops"])
def test_bad_previous_run_fails_before_writing(data, tmp_path, at_root, capsys, content):
    bad = tmp_path / "prev.json"
    bad.write_text(content, encoding="utf-8")
    code = rct.run(_argv(tmp_path, "--previous-run", str(bad)), data=data)
    assert code != 0 and "prev.json" in capsys.readouterr().err
    assert _written(tmp_path) == []


def test_decisions_file_is_applied(data, tmp_path, at_root):
    decisions = tmp_path / "decisions.json"
    decisions.write_text('{"New Recording 245.m4a": "unknown"}', encoding="utf-8")
    opts = rct.parse_args(_argv(tmp_path, "--decisions", str(decisions)))
    outputs = rct.execute(opts, data)
    unknown = {_short(e.recording_file): e.reason for e in outputs.result.unknown_entries}
    assert "245" in unknown
    assert outputs.evidence["RECORDINGS\\New Recording 245.m4a"].reason == (
        "decision file: marked unknown")


def test_previous_run_file_round_trips(first_run, data, tmp_path, at_root):
    tmp, _, _ = first_run
    starts = _dirs(tmp)[1] / "chain_starts.json"
    opts = rct.parse_args(_argv(tmp_path, "--previous-run", str(starts)))
    report = rct.execute(opts, data).report_text
    assert "MOVED SINCE PREVIOUS RUN" not in report

    edited = json.loads(starts.read_text(encoding="utf-8"))
    edited["New Recording 245.m4a"] += 5.0
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(edited), encoding="utf-8")
    opts = rct.parse_args(_argv(tmp_path, "--previous-run", str(changed)))
    report = rct.execute(opts, data).report_text
    section = report.split("MOVED SINCE PREVIOUS RUN\n", 1)[1].split("\n\n", 1)[0]
    moved = section.splitlines()
    assert len(moved) == 1 and "New Recording 245.m4a: moved from" in moved[0]


def test_chain_starts_json_format(first_run):
    tmp, _, outputs = first_run
    text = (_dirs(tmp)[1] / "chain_starts.json").read_text(encoding="utf-8")
    starts = json.loads(text)
    assert list(starts) == sorted(starts)
    assert len(starts) == EXPECTED_RECORDINGS
    assert all("\\" not in k and "/" not in k for k in starts)
    assert all(round(v, 3) == v for v in starts.values())
    clip_starts = {Path(c.recording_file.replace("\\", "/")).name: c.timeline_start
                   for t in outputs.plan.tracks for c in t.clips}
    assert starts == pytest.approx(clip_starts, abs=1e-9)


def test_unknown_recordings_are_after_all_placed_clips(first_run):
    _, _, outputs = first_run
    result = outputs.result
    placed_end = max(c.timeline_end for c in result.clips)
    assert all(c.timeline_start >= placed_end for c in result.unknown_clips)
    if result.unknown_clips:
        last_track = outputs.plan.tracks[-1]
        assert {c.recording_file for c in last_track.clips} == {
            c.recording_file for c in result.unknown_clips}


def test_markers_follow_the_option(first_run, data, tmp_path, at_root):
    _, opts, outputs = first_run
    with_markers = otio.adapters.read_from_file(str(rct.output_paths(opts)["otio"]))
    assert len(with_markers.tracks.markers) == len(outputs.result.breaks) > 0
    plain = rct.parse_args(_argv(tmp_path))
    rct.execute(plain, data)
    without = otio.adapters.read_from_file(str(rct.output_paths(plain)["otio"]))
    assert len(without.tracks.markers) == 0


def test_clip_metadata_written_for_every_clip(first_run):
    _, opts, outputs = first_run
    timeline = otio.adapters.read_from_file(str(rct.output_paths(opts)["otio"]))
    roles = {}
    for clip in timeline.find_clips():
        chain = clip.metadata["whisperx_chain"]
        assert set(chain) == {"role", "likely_best_take", "ignored_segments",
                              "unknown_reason", "tied_candidates"}
        roles[clip.name] = chain["role"]
    assert sum(r == "unknown" for r in roles.values()) == len(outputs.result.unknown_clips)


def _placed_ranges(outputs) -> dict[str, tuple[int, int]]:
    return {_short(c.recording_file): (c.master_first_word, c.master_last_word)
            for c in outputs.result.clips}


def test_spec_examples_on_real_data(first_run):
    _, _, outputs = first_run
    placed = _placed_ranges(outputs)
    for name in ("245", "246", "247", "248", "249", "250", "251"):
        assert placed[name] == (1750, 1751), name
    assert placed["305"] == (2871, 2929)
    assert placed["273"] == (2125, 2158)
    assert placed["228"] == (1294, 1355)
    unknown = {_short(e.recording_file) for e in outputs.result.unknown_entries}
    assert "262" in unknown


@pytest.mark.xfail(strict=True, reason=(
    "FINDING (task-15 report): 230(1) 'One final chip.' matches master sentence "
    "915-917 exactly, so D17/D19 place it there; the '2 tied at 1.0' in Q5c are "
    "verification similarities of a non-sentence span (912-914)."))
def test_spec_230_1_is_unknown(first_run):
    _, _, outputs = first_run
    unknown = {_short(e.recording_file) for e in outputs.result.unknown_entries}
    assert "230(1)" in unknown


@pytest.mark.xfail(strict=True, reason=(
    "FINDING (task-15 report): 262 is unknown (no usable anchors at its chosen "
    "span) but lists no tied candidates: by Candidate.score its best partial "
    "candidate (2532-2533, 1.464) is unique; the tie in Q5c is between "
    "verification similarities (alternative_alignments, 9 at 0.1425)."))
def test_spec_262_lists_tied_candidates(first_run):
    _, _, outputs = first_run
    entries = {_short(e.recording_file): e for e in outputs.result.unknown_entries}
    assert len(entries["262"].candidates) >= 2
