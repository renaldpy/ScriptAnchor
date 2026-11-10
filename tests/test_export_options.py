"""Tests for export options (D13 markers, D23 fps, D24 names/metadata)."""

import json
import wave
from dataclasses import dataclass

import opentimelineio as otio
import pytest

from engine import otio_export
from engine.audio_clip_planner import make_clip
from engine.otio_export import (
    build_otio_timeline,
    build_otio_timeline_result,
    write_otio,
    write_xmeml,
)
from engine.timeline_export import build_export_plan, seconds_to_frame
from engine.track_assignment import assign_tracks
from utils.models import TimelineExportSettings

FPS = 24.0


@dataclass(frozen=True)
class Brk:
    timeline_time: float
    first_missing_word: int
    last_missing_word: int


def _wav(path, seconds: float) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * int(seconds * 8000))


@pytest.fixture
def env(tmp_path, monkeypatch):
    rec = tmp_path / "RECORDINGS"
    rec.mkdir()
    monkeypatch.setattr(otio_export, "RECORDINGS_DIR", rec.resolve())
    paths = {}
    for name, secs in (("a", 4.0), ("b", 2.0), ("u", 1.0)):
        _wav(rec / f"{name}.wav", secs)
        paths[name] = str(rec / f"{name}.wav")
    return tmp_path, paths


def _export(paths, fps=FPS, mixed=False):
    unmatched = [make_clip(paths["u"], 0.0, 1.0, reason="unknown")]
    if mixed:
        unmatched.append(make_clip(paths["b"], 5.0, 2.0, reason="placed"))
    plan = assign_tracks(
        placed=[make_clip(paths["a"], 0.0, 4.0, reason="placed")],
        unmatched=unmatched,
    )
    return build_export_plan(plan, TimelineExportSettings(fps=fps, timeline_name="t"))


@pytest.mark.parametrize("bad", [0, 0.0, -24.0, float("nan"), float("inf")])
def test_fps_zero_or_negative_rejected(env, bad):
    _, paths = env
    plan = assign_tracks(placed=[make_clip(paths["a"], 0.0, 4.0, reason="placed")])
    with pytest.raises(ValueError, match="fps"):
        build_export_plan(plan, TimelineExportSettings(fps=bad, timeline_name="t"))


def test_markers_written_at_break_times_with_missing_range_in_name(env):
    _, paths = env
    export = _export(paths)
    breaks = [Brk(2.5, 7, 7), Brk(1.0, 3, 5)]  # unsorted on purpose
    tl = build_otio_timeline(export, markers=breaks)
    markers = list(tl.tracks.markers)
    assert [m.name for m in markers] == [
        "Script words 3-5 not recorded",
        "Script word 7 not recorded",
    ]
    assert [m.marked_range.start_time.value for m in markers] == [
        seconds_to_frame(1.0, FPS),
        seconds_to_frame(2.5, FPS),
    ]
    for m in markers:
        assert m.marked_range.duration.value == 0
        assert m.marked_range.start_time.rate == FPS


def test_marker_frames_use_the_given_fps(env):
    _, paths = env
    tl = build_otio_timeline(_export(paths, fps=30.0), markers=[Brk(2.0, 1, 2)])
    assert list(tl.tracks.markers)[0].marked_range.start_time.value == 60


def test_no_markers_by_default(env):
    _, paths = env
    export = _export(paths)
    default = build_otio_timeline(export)
    assert len(default.tracks.markers) == 0
    explicit = build_otio_timeline(export, markers=())
    assert otio.adapters.write_to_string(default) == otio.adapters.write_to_string(
        explicit
    )


def test_result_builder_forwards_markers_and_metadata(env):
    _, paths = env
    result = build_otio_timeline_result(
        _export(paths),
        markers=[Brk(1.0, 1, 1)],
        clip_metadata={paths["a"]: {"best_take": True}},
    )
    tl = result.otio_timeline
    assert len(tl.tracks.markers) == 1
    clip = next(iter(tl.tracks[0].find_clips()))
    assert clip.metadata["whisperx_chain"] == {"best_take": True}


def test_unknown_track_named_unused(env):
    _, paths = env
    tl = build_otio_timeline(_export(paths))
    assert [t.name for t in tl.tracks] == ["", "Unused"]


def test_mixed_reason_track_keeps_empty_name(env):
    _, paths = env
    tl = build_otio_timeline(_export(paths, mixed=True))
    assert [t.name for t in tl.tracks] == ["", ""]


def test_clip_metadata_has_reason_candidates_and_best_take_flag(env):
    tmp_path, paths = env
    meta = {
        "reason": "placed",
        "candidates": [[1, 10, 0.9], [20, 29, 0.8]],
        "best_take": True,
        "ignored_segments": [[3.0, 4.0]],
    }
    plain = build_otio_timeline(_export(paths))
    tl = build_otio_timeline(_export(paths), clip_metadata={paths["a"]: meta})
    out = tmp_path / "x" / "t.otio"
    write_otio(tl, str(out))
    back = otio.adapters.read_from_file(str(out))
    clips = {c.name: c for c in back.find_clips()}
    chain = clips["a.wav"].metadata["whisperx_chain"]
    assert chain["best_take"] is True
    assert chain["reason"] == "placed"
    assert [list(c) for c in chain["candidates"]] == meta["candidates"]
    assert "whisperx_chain" not in clips["u.wav"].metadata
    plain_clips = {c.name: c for c in plain.find_clips()}
    assert (
        clips["a.wav"].metadata["whisperx_alignment"]
        == plain_clips["a.wav"].metadata["whisperx_alignment"]
    )


def test_non_json_metadata_rejected_naming_recording(env):
    _, paths = env
    with pytest.raises(ValueError, match="a.wav"):
        build_otio_timeline(_export(paths), clip_metadata={paths["a"]: {"x": object()}})


def test_default_output_is_free_of_new_entries(env):
    _, paths = env
    tl = build_otio_timeline(_export(paths, mixed=True))
    assert len(tl.tracks.markers) == 0
    assert all("whisperx_chain" not in c.metadata for c in tl.find_clips())
    assert all(t.name == "" for t in tl.tracks)
    json.loads(otio.adapters.write_to_string(tl))


def test_xmeml_write_with_markers_does_not_raise(env):
    tmp_path, paths = env
    tl = build_otio_timeline(_export(paths), markers=[Brk(1.0, 1, 2)])
    out = tmp_path / "o.xml"
    try:
        write_xmeml(tl, str(out))
    except otio.exceptions.NoKnownAdapterError:  # adapter not installed
        pytest.skip("fcp_xml adapter not installed")
    assert out.exists()


# ---- fix round 1 ----

@pytest.mark.parametrize("bad", [0, -24.0, float("nan"), float("inf")])
@pytest.mark.parametrize("builder_name", ["build_export_plan", "build_export_plan_result"])
def test_both_plan_builders_raise_for_bad_fps(env, bad, builder_name):
    from engine import timeline_export

    _, paths = env
    plan = assign_tracks(placed=[make_clip(paths["a"], 0.0, 4.0, reason="placed")])
    builder = getattr(timeline_export, builder_name)
    with pytest.raises(ValueError, match="fps"):
        builder(plan, TimelineExportSettings(fps=bad, timeline_name="t"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_metadata_rejected_naming_recording(env, bad):
    _, paths = env
    with pytest.raises(ValueError, match="a.wav"):
        build_otio_timeline(_export(paths), clip_metadata={paths["a"]: {"score": bad}})


def test_unmatched_clip_metadata_key_rejected_naming_it(env):
    _, paths = env
    with pytest.raises(ValueError, match="typo.wav"):
        build_otio_timeline(
            _export(paths),
            clip_metadata={paths["a"]: {"x": 1}, "RECORDINGS/typo.wav": {"x": 2}},
        )
    with pytest.raises(ValueError, match="typo.wav"):
        build_otio_timeline_result(
            _export(paths), clip_metadata={"RECORDINGS/typo.wav": {"x": 2}}
        )


def test_all_matching_or_empty_clip_metadata_passes(env):
    _, paths = env
    export = _export(paths)
    build_otio_timeline(
        export, clip_metadata={paths["a"]: {"x": 1}, paths["u"]: {"x": 2}}
    )
    base = otio.adapters.write_to_string(build_otio_timeline(export))
    for empty in (None, {}):
        got = otio.adapters.write_to_string(
            build_otio_timeline(export, clip_metadata=empty)
        )
        assert got == base


def test_marker_at_zero_is_frame_zero(env):
    _, paths = env
    tl = build_otio_timeline(_export(paths), markers=[Brk(0.0, 1, 1)])
    assert list(tl.tracks.markers)[0].marked_range.start_time.value == 0


def test_marker_beyond_timeline_end_not_clamped_and_writes(env):
    tmp_path, paths = env
    tl = build_otio_timeline(_export(paths), markers=[Brk(100.0, 1, 2)])
    assert list(tl.tracks.markers)[0].marked_range.start_time.value == 2400
    write_otio(tl, str(tmp_path / "o" / "t.otio"))
    write_xmeml(tl, str(tmp_path / "o" / "t.xml"))


def test_result_builder_empty_markers_same_as_omitted(env):
    _, paths = env
    export = _export(paths)
    a = build_otio_timeline_result(export).otio_timeline
    b = build_otio_timeline_result(export, markers=[]).otio_timeline
    assert otio.adapters.write_to_string(a) == otio.adapters.write_to_string(b)
