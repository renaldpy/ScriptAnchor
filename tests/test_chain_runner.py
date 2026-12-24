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
NL2 = chr(10) * 2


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
        "word_coverage": dbg / "chain_word_coverage.json",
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
                              "unknown_reason", "tied_candidates", "evidence_span"}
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


def test_spec_230_1_is_placed_on_its_whole_sentence(first_run):
    # 'One final chip.' matches master sentence 915-917 exactly, so D17 places
    # it there (the Q5c "tie" was between verification similarities).
    _, _, outputs = first_run
    assert _placed_ranges(outputs)["230(1)"] == (915, 917)


def test_spec_262_is_unknown_with_reason_and_evidence_span(first_run):
    # Its unique best partial candidate (2532-2533) holds none of its matched
    # words, so the chain has no usable anchor; the span is reported (item 2).
    _, _, outputs = first_run
    entries = {_short(e.recording_file): e for e in outputs.result.unknown_entries}
    assert entries["262"].reason == "no usable anchors (no shared-word evidence)"
    assert entries["262"].evidence_span == (2532, 2533)
    assert entries["262"].candidates == ()
    report = (_dirs(first_run[0])[1] / "chain_report.txt").read_text(encoding="utf-8")
    assert ("New Recording 262.m4a: no usable anchors (no shared-word evidence)"
            in report)
    assert ("evidence pointed at words 2532-2533; none of its matched words lie there"
            in report)


# ------------------------------------------------------------ fix round 1


def _fake_outputs(tag: str):
    from types import SimpleNamespace
    timeline = otio.schema.Timeline(name=tag)
    return SimpleNamespace(
        otio_result=SimpleNamespace(otio_timeline=timeline),
        report_text=f"report {tag}\n", starts={"a.m4a": 1.0},
        word_coverage=[],
    )


def _seed_old_files(opts) -> dict:
    old = {}
    for key, path in rct.output_paths(opts).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"old {key}", encoding="utf-8")
        old[path] = path.read_bytes()
    return old


def _temps(tmp: Path) -> list[Path]:
    return [p for p in tmp.rglob("*") if p.name.endswith(".tmp")]


def test_write_success_leaves_no_temp_files(tmp_path):
    opts = rct.parse_args(_argv(tmp_path, "--format", "both"))
    old = _seed_old_files(opts)
    rct.write_outputs(_fake_outputs("new"), opts)
    assert _temps(tmp_path) == []
    paths = rct.output_paths(opts)
    assert all(paths[k].read_bytes() != old[paths[k]] for k in paths)
    assert paths["report"].read_text(encoding="utf-8") == "report new\n"
    assert json.loads(paths["starts"].read_text(encoding="utf-8")) == {"a.m4a": 1.0}
    assert otio.adapters.read_from_file(str(paths["otio"])).name == "new"


def test_failure_in_second_write_changes_nothing(tmp_path, monkeypatch):
    opts = rct.parse_args(_argv(tmp_path, "--format", "both"))
    old = _seed_old_files(opts)

    def boom(*_args, **_kwargs):
        raise OSError("disk full (injected)")

    monkeypatch.setattr(rct, "write_xmeml", boom)
    with pytest.raises(OSError, match="injected"):
        rct.write_outputs(_fake_outputs("new"), opts)
    assert {p: p.read_bytes() for p in old} == old
    assert _temps(tmp_path) == []


def test_failing_replace_cleans_remaining_temps(tmp_path, monkeypatch):
    opts = rct.parse_args(_argv(tmp_path, "--format", "both"))
    _seed_old_files(opts)
    real_replace = os.replace
    calls = []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise OSError("replace failed (injected)")
        real_replace(src, dst)

    monkeypatch.setattr(rct.os, "replace", flaky)
    with pytest.raises(OSError, match="injected"):
        rct.write_outputs(_fake_outputs("new"), opts)
    assert _temps(tmp_path) == []


def test_run_reports_os_error_without_traceback(tmp_path, monkeypatch, capsys):
    def denied(*_args, **_kwargs):
        raise PermissionError("access denied (injected)")

    monkeypatch.setattr(rct, "execute", denied)
    assert rct.run(_argv(tmp_path)) == 1
    err = capsys.readouterr().err
    assert "access denied (injected)" in err and "Traceback" not in err


def test_report_starts_with_notes_block(first_run):
    tmp, _, outputs = first_run
    text = (_dirs(tmp)[1] / "chain_report.txt").read_text(encoding="utf-8")
    assert text.startswith("NOTES\n")
    notes = text.split("\n\n", 1)[0]
    assert "creation time" in notes and "copying RECORDINGS" in notes
    assert "possibly fallback duration (ffprobe failed?): 0" in notes
    assert "CHAIN TIMELINE REVIEW REPORT" in text.split("\n\n", 1)[1]
    assert "possibly fallback duration" in text.split("EXPORT", 1)[1]


def test_order_by_creation_time_changes_take_positions(data, first_run, at_root):
    import dataclasses
    _, _, by_ctime = first_run
    name_order = dataclasses.replace(
        data, creation_times={n: 0.0 for n in data.creation_times})
    by_name = rct.build_outputs(rct.parse_args([]), name_order)
    differing = [n for n, s in by_ctime.starts.items() if by_name.starts[n] != s]
    assert differing, "creation-time order is documented to affect positions"


@pytest.mark.parametrize("entry", [
    '{"first_word": 99999}', '{"first_word": 100, "last_word": 2930}',
])
def test_decision_word_outside_script_fails_before_writing(
        data, tmp_path, at_root, capsys, entry):
    bad = tmp_path / "decisions.json"
    bad.write_text('{"New Recording 245.m4a": %s}' % entry, encoding="utf-8")
    code = rct.run(_argv(tmp_path, "--decisions", str(bad)), data=data)
    err = capsys.readouterr().err
    assert code == 1
    assert "New Recording 245.m4a" in err and "0..2929" in err
    assert _written(tmp_path) == []


@pytest.mark.parametrize("content", ['{"New Recording 245.m4a": "maybe"}', "{broken"])
def test_decisions_error_names_file_once(data, tmp_path, at_root, capsys, content):
    bad = tmp_path / "decisions.json"
    bad.write_text(content, encoding="utf-8")
    assert rct.run(_argv(tmp_path, "--decisions", str(bad)), data=data) == 1
    assert capsys.readouterr().err.count(str(bad)) == 1


@pytest.mark.parametrize("flag", ["--decisions", "--previous-run"])
def test_directory_as_input_file_is_a_clean_error(data, tmp_path, at_root, capsys, flag):
    folder = tmp_path / "a_folder"
    folder.mkdir()
    code = rct.run(_argv(tmp_path, flag, str(folder)), data=data)
    err = capsys.readouterr().err
    assert code == 1 and "a_folder" in err and "Traceback" not in err
    assert _written(tmp_path) == []


def test_unknown_previous_run_names_are_kept_and_listed(data, tmp_path, at_root, capsys):
    prev = tmp_path / "prev.json"
    prev.write_text('{"Ghost Recording.m4a": 3.0, "New Recording 245.m4a": 0.0}',
                    encoding="utf-8")
    assert rct.run(_argv(tmp_path, "--previous-run", str(prev)), data=data) == 0
    out = capsys.readouterr().out
    assert "Ghost Recording.m4a" in out
    report = (_dirs(tmp_path)[1] / "chain_report.txt").read_text(encoding="utf-8")
    assert "Ghost Recording.m4a" in report.split("\n\n", 1)[0]
    assert "Ghost Recording.m4a: removed (was at 3.000)" in report


def _shorten(recording):
    import dataclasses
    from utils.chain_assembly import fallback_end
    return dataclasses.replace(recording, duration=fallback_end(recording))


def _inject(data, shorten_count=1):
    import dataclasses
    recs = list(data.recordings)
    for i in range(shorten_count):
        recs[i] = _shorten(recs[i])
    return dataclasses.replace(data, recordings=tuple(recs))


def _fake_probe(monkeypatch, results):
    """Replace the runner's probe; results is a list consumed per call or a value."""
    calls = []

    def probe(media_file):
        calls.append(media_file)
        if isinstance(results, list):
            return results[len(calls) - 1] if len(calls) <= len(results) else None
        return results

    monkeypatch.setattr(rct, "probe_duration", probe)
    return calls


def _bare(full: str) -> str:
    return Path(full.replace("\\", "/")).name


def test_fallback_like_duration_is_reported_when_allowed(data, at_root, monkeypatch):
    calls = _fake_probe(monkeypatch, None)
    target = data.recordings[0]
    outputs = rct.build_outputs(
        rct.parse_args(["--allow-fallback-durations"]), _inject(data))
    notes = outputs.report_text.split("\n\n", 1)[0]
    assert f"possibly fallback duration (ffprobe failed?): 1: {_bare(target.recording_file)}" in notes
    assert "possibly fallback duration (ffprobe failed?): 1 (see NOTES)" in outputs.report_text
    assert calls == [target.recording_file] * 3


def test_reprobe_success_on_second_attempt_uses_probed_duration(data, at_root, monkeypatch):
    target = data.recordings[0]
    calls = _fake_probe(monkeypatch, [None, target.duration])
    outputs = rct.build_outputs(rct.parse_args([]), _inject(data))
    assert calls == [target.recording_file] * 2
    clip = next(c for t in outputs.plan.tracks for c in t.clips
                if c.recording_file == target.recording_file)
    assert clip.source_end == target.duration
    notes = outputs.report_text.split("\n\n", 1)[0]
    assert f"duration re-probed (ffprobe had failed once): {_bare(target.recording_file)}" in notes
    assert "possibly fallback duration (ffprobe failed?): 0" in notes


def test_reprobe_failing_three_times_fails_before_writing(data, tmp_path, at_root,
                                                          monkeypatch, capsys):
    calls = _fake_probe(monkeypatch, None)
    target = data.recordings[0]
    code = rct.run(_argv(tmp_path, "--format", "both"), data=_inject(data))
    err = capsys.readouterr().err
    assert code == 1
    assert calls == [target.recording_file] * 3
    assert _bare(target.recording_file) in err
    assert "ffprobe failed or is unavailable; clips would be too short (whole-file rule)" in err
    assert _written(tmp_path) == []


def test_allow_fallback_durations_proceeds_and_notes(data, tmp_path, at_root,
                                                     monkeypatch, capsys):
    _fake_probe(monkeypatch, None)
    target = _bare(data.recordings[0].recording_file)
    code = rct.run(_argv(tmp_path, "--allow-fallback-durations"), data=_inject(data))
    out = capsys.readouterr().out
    assert code == 0
    assert f"possibly fallback duration (ffprobe failed?): 1: {target}" in out
    report = (_dirs(tmp_path)[1] / "chain_report.txt").read_text(encoding="utf-8")
    assert f"possibly fallback duration (ffprobe failed?): 1: {target}" in report


def test_all_recordings_flagged_gives_short_message(data, tmp_path, at_root,
                                                    monkeypatch, capsys):
    _fake_probe(monkeypatch, None)
    injected = _inject(data, shorten_count=len(data.recordings))
    code = rct.run(_argv(tmp_path), data=injected)
    err = capsys.readouterr().err
    assert code == 1
    assert f"all {EXPECTED_RECORDINGS} recordings" in err and "PATH" in err
    assert err.count(".m4a") == 10
    assert f"and {EXPECTED_RECORDINGS - 10} more" in err
    assert _written(tmp_path) == []


def test_no_flagged_recordings_never_reprobes(data, at_root, monkeypatch):
    calls = _fake_probe(monkeypatch, 1.0)
    outputs = rct.build_outputs(rct.parse_args([]), data)
    assert calls == []
    assert "re-probed" not in outputs.report_text


# ------------------------------------------------------------ final review


def test_position_decision_without_matched_words_places_262_as_join(
        data, tmp_path, at_root):
    decisions = tmp_path / "decisions.json"
    decisions.write_text(
        '{"New Recording 262.m4a": {"first_word": 1000, "last_word": 1003}}',
        encoding="utf-8")
    opts = rct.parse_args(_argv(tmp_path, "--decisions", str(decisions)))
    outputs = rct.execute(opts, data)
    placed = _placed_ranges(outputs)
    assert placed["262"] == (1000, 1003)
    assert outputs.result.unknown_entries == ()
    assert "262" not in {_short(c.recording_file) for c in outputs.result.unknown_clips}
    report = (_dirs(tmp_path)[1] / "chain_report.txt").read_text(encoding="utf-8")
    assert ("New Recording 262.m4a: placed by a person's decision at words "
            "1000-1003; no matched word lies there, joined after") in report
    assert "by script position" in report
    assert "unknown recordings: 0" in report


def _stat(**fields):
    from types import SimpleNamespace
    return SimpleNamespace(**fields)


def test_creation_time_prefers_birth_time(monkeypatch):
    monkeypatch.setattr(rct.os, "stat", lambda _p: _stat(st_birthtime=5.0, st_ctime=9.0))
    monkeypatch.setattr(rct.sys, "platform", "darwin")
    assert rct._creation_time("a.m4a") == 5.0


def test_creation_time_uses_ctime_on_windows(monkeypatch):
    monkeypatch.setattr(rct.os, "stat", lambda _p: _stat(st_ctime=9.0))
    monkeypatch.setattr(rct.sys, "platform", "win32")
    assert rct._creation_time("a.m4a") == 9.0
    assert rct.creation_time_available() is True


def test_creation_time_unavailable_elsewhere_falls_back_to_name_order(monkeypatch):
    monkeypatch.setattr(rct.os, "stat", lambda _p: _stat(st_ctime=9.0))
    monkeypatch.setattr(rct.sys, "platform", "linux")
    assert rct._creation_time("a.m4a") == 0.0
    assert rct.creation_time_available() is False


def test_name_order_note_when_creation_time_unavailable(data, at_root):
    import dataclasses
    by_name = dataclasses.replace(
        data, creation_times={n: 0.0 for n in data.creation_times},
        creation_time_available=False)
    notes = rct.build_outputs(rct.parse_args([]), by_name).report_text.split(NL2, 1)[0]
    assert "creation time is unavailable" in notes and "name order" in notes


def _deep_json(path: Path) -> Path:
    depth = 100_000
    path.write_text("[" * depth + "]" * depth, encoding="utf-8")
    return path


def test_deeply_nested_previous_run_is_a_clean_value_error(tmp_path):
    deep = _deep_json(tmp_path / "deep_prev.json")
    with pytest.raises(ValueError, match="deep_prev.json"):
        rct.load_previous_run(deep)


def test_deeply_nested_decisions_is_a_clean_value_error(tmp_path):
    from utils.decisions_file import load_decisions
    deep = _deep_json(tmp_path / "deep_dec.json")
    with pytest.raises(ValueError, match="deep_dec.json"):
        load_decisions(deep, set())


def test_zero_length_recording_does_not_crash_the_run(data, at_root):
    import dataclasses
    recs = list(data.recordings)
    target = recs[5]
    recs[5] = dataclasses.replace(target, duration=0.0)
    outputs = rct.build_outputs(rct.parse_args([]),
                                dataclasses.replace(data, recordings=tuple(recs)))
    bare = _bare(target.recording_file)
    unknown = [e.recording_file for e in outputs.result.unknown_entries]
    assert target.recording_file in unknown
    exported = {c.recording_file for t in outputs.plan.tracks for c in t.clips}
    assert target.recording_file not in exported
    assert len(exported) == EXPECTED_RECORDINGS - 1
    notes = outputs.report_text.split(NL2, 1)[0]
    assert f"zero-length file, not exported: {bare}" in notes
    assert f"  {bare}: file duration is not positive" in outputs.report_text
