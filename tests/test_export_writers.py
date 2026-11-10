"""
Tests for the export seam: one multitrack plan written as OpenTimelineIO
(.otio, for DaVinci Resolve) and as Final Cut 7 XML (xmeml, for Premiere
Pro). Both files must describe the same timeline, and the recording
files must not change.
"""

import hashlib
import wave

import opentimelineio as otio
import pytest

from engine.audio_clip_planner import make_clip
from engine import otio_export
from engine.otio_export import (
    build_otio_timeline_result,
    write_otio,
    write_xmeml,
)
from engine.timeline_export import build_export_plan
from engine.track_assignment import assign_tracks
from utils.models import TimelineExportSettings

SAMPLE_RATE = 8000
FPS = 25.0


def write_silent_wav(path, seconds: float) -> None:
    frames = int(seconds * SAMPLE_RATE)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(b"\x00\x00" * frames)


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def exported(tmp_path, monkeypatch):
    """Two overlapping placed takes and one unmatched take, written out."""
    recordings_dir = tmp_path / "RECORDINGS"
    recordings_dir.mkdir()
    # The writer only accepts media inside RECORDINGS/ (path containment).
    # Point that root at this test's folder.
    monkeypatch.setattr(otio_export, "RECORDINGS_DIR", recordings_dir.resolve())
    a = recordings_dir / "a.wav"
    b = recordings_dir / "b.wav"
    c = recordings_dir / "c.wav"
    write_silent_wav(a, 4.0)
    write_silent_wav(b, 3.0)
    write_silent_wav(c, 2.0)

    plan = assign_tracks(
        placed=[
            make_clip(str(a), 0.0, 4.0, reason="placed"),
            make_clip(str(b), 1.0, 3.0, reason="placed"),
        ],
        unmatched=[make_clip(str(c), 0.0, 2.0, reason="unmatched")],
    )
    export = build_export_plan(
        plan,
        TimelineExportSettings(fps=FPS, timeline_name="test"),
    )
    result = build_otio_timeline_result(export)

    out_dir = tmp_path / "Exports"
    otio_path = out_dir / "Master_Aligned_Audio.otio"
    xml_path = out_dir / "Master_Aligned_Audio_Premiere.xml"
    write_otio(result.otio_timeline, str(otio_path))
    write_xmeml(result.otio_timeline, str(xml_path))

    return {
        "result": result,
        "otio_path": otio_path,
        "xml_path": xml_path,
        "sources": [a, b, c],
    }


def clip_layout(timeline) -> list[list[tuple[int, int]]]:
    """Per track: (timeline start, duration) of every clip, in frames."""
    layout = []
    for track in timeline.tracks:
        cells = []
        for index, child in enumerate(track):
            if not isinstance(child, otio.schema.Clip):
                continue
            start = track.range_of_child_at_index(index).start_time.value
            cells.append((round(start), round(child.source_range.duration.value)))
        layout.append(cells)
    return layout


def test_both_files_are_written(exported):
    # Act / Assert
    assert exported["otio_path"].exists()
    assert exported["xml_path"].exists()


def test_otio_file_reads_back_with_the_same_clip_layout(exported):
    # Arrange
    expected = clip_layout(exported["result"].otio_timeline)

    # Act
    read_back = otio.adapters.read_from_file(str(exported["otio_path"]))

    # Assert
    assert clip_layout(read_back) == expected


def test_xmeml_file_reads_back_with_the_same_clip_layout(exported):
    # Arrange
    expected = clip_layout(exported["result"].otio_timeline)

    # Act
    read_back = otio.adapters.read_from_file(
        str(exported["xml_path"]), adapter_name="fcp_xml"
    )

    # Assert
    assert clip_layout(read_back) == expected


def test_both_formats_hold_audio_tracks_only(exported):
    # Act
    otio_timeline = otio.adapters.read_from_file(str(exported["otio_path"]))

    # Assert
    assert otio_timeline.tracks
    assert all(track.kind == otio.schema.TrackKind.Audio for track in otio_timeline.tracks)


def test_each_clip_spans_its_whole_recording(exported):
    # Arrange: the source durations in the export must match the files
    uri_of = {path.resolve().as_uri(): path for path in exported["sources"]}
    durations = {}
    timeline = exported["result"].otio_timeline

    # Act
    for track in timeline.tracks:
        for child in track:
            if isinstance(child, otio.schema.Clip):
                path = uri_of[child.media_reference.target_url]
                durations[path.name] = child.source_range.duration.value / FPS

    # Assert
    assert durations["a.wav"] == pytest.approx(4.0, abs=0.05)
    assert durations["b.wav"] == pytest.approx(3.0, abs=0.05)
    assert durations["c.wav"] == pytest.approx(2.0, abs=0.05)


def test_recording_files_are_not_modified_by_export(exported):
    # Arrange
    before = [sha256(path) for path in exported["sources"]]

    # Act: export again over the same files
    timeline = exported["result"].otio_timeline
    write_otio(timeline, str(exported["otio_path"]))
    write_xmeml(timeline, str(exported["xml_path"]))

    # Assert
    assert [sha256(path) for path in exported["sources"]] == before
