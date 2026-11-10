"""Tests for the read-only DaVinci Resolve .drt reader."""
import zipfile
from pathlib import Path

import pytest

from utils import drt_reader
from utils.drt_reader import EditorClip, read_drt_clips

SEQ = "SeqContainer/abc.xml"


def clip_xml(name, start, duration):
    parts = []
    if name is not None:
        parts.append(f"<Name>{name}</Name>")
    if start is not None:
        parts.append(f"<Start>{start}</Start>")
    if duration is not None:
        parts.append(f"<Duration>{duration}</Duration>")
    return "<Sm2TiAudioClip DbId='x'>" + "".join(parts) + "</Sm2TiAudioClip>"


def seq_xml(tracks):
    body = "".join(
        "<Element><Sm2TiTrack DbId='t'>" + "".join(clips) + "</Sm2TiTrack></Element>"
        for clips in tracks
    )
    return f"<?xml version='1.0'?><Sm2SequenceContainer>{body}</Sm2SequenceContainer>"


def make_drt(tmp_path, members, name="t.drt"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        for member, data in members.items():
            zf.writestr(member, data)
    return path


def simple(tmp_path, tracks):
    return make_drt(tmp_path, {SEQ: seq_xml(tracks), "project.xml": "<p/>"})


def test_reads_name_track_start_duration(tmp_path):
    path = simple(tmp_path, [
        [clip_xml("a.m4a", 86400, 448)],
        [clip_xml("b.m4a", 86448, 24)],
    ])
    assert read_drt_clips(path) == [
        EditorClip("a.m4a", 0, 0.0, round(448 / 24, 6)),
        EditorClip("b.m4a", 1, 2.0, 1.0),
    ]


def test_frame_pipe_hex_uses_leading_integer(tmp_path):
    path = simple(tmp_path, [[clip_xml("a.m4a", "86448|abcdef", "48|0f")]])
    (c,) = read_drt_clips(path)
    assert (c.start_seconds, c.duration_seconds) == (2.0, 2.0)


def test_bad_zip_rejected_with_path(tmp_path):
    path = tmp_path / "bad.drt"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="bad.drt"):
        read_drt_clips(path)


def test_corrupt_zip_rejected(tmp_path):
    path = simple(tmp_path, [[clip_xml("a", 86400, 24)]])
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.drt"):
        read_drt_clips(tmp_path / "nope.drt")


def test_sorted_by_start_track_name(tmp_path):
    path = simple(tmp_path, [
        [clip_xml("z", 86500, 24), clip_xml("b", 86400, 24)],
        [clip_xml("a", 86400, 24)],
    ])
    assert [(c.start_seconds > 0, c.track, c.recording_file)
            for c in read_drt_clips(path)] == [
        (False, 0, "b"), (False, 1, "a"), (True, 0, "z")]


def test_custom_fps_and_origin(tmp_path):
    path = simple(tmp_path, [[clip_xml("a", 1100, 50)]])
    (c,) = read_drt_clips(path, fps=50.0, origin_frames=1000)
    assert (c.start_seconds, c.duration_seconds) == (2.0, 1.0)


@pytest.mark.parametrize("fps", [0, -1.0])
def test_nonpositive_fps_rejected(tmp_path, fps):
    path = simple(tmp_path, [[]])
    with pytest.raises(ValueError, match="fps"):
        read_drt_clips(path, fps=fps)


def test_zero_seqcontainer_rejected(tmp_path):
    path = make_drt(tmp_path, {"project.xml": "<p/>"})
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_two_seqcontainers_rejected(tmp_path):
    xml = seq_xml([[]])
    path = make_drt(tmp_path, {"SeqContainer/a.xml": xml, "SeqContainer/b.xml": xml})
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_clip_missing_duration_names_clip(tmp_path):
    path = simple(tmp_path, [[clip_xml("lost.m4a", 86400, None)]])
    with pytest.raises(ValueError, match="lost.m4a"):
        read_drt_clips(path)


def test_non_integer_frames_rejected(tmp_path):
    path = simple(tmp_path, [[clip_xml("odd.m4a", "abc", 24)]])
    with pytest.raises(ValueError, match="odd.m4a"):
        read_drt_clips(path)


@pytest.mark.parametrize("prefix", [
    "<!DOCTYPE x>",
    "<!DOCTYPE x [<!ENTITY a 'b'>]>",
])
def test_doctype_entity_rejected(tmp_path, prefix):
    path = make_drt(tmp_path, {SEQ: prefix + seq_xml([[]])})
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_malformed_xml_rejected(tmp_path):
    path = make_drt(tmp_path, {SEQ: "<a><b></a>"})
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_oversize_member_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(drt_reader, "MAX_MEMBER_BYTES", 10)
    path = simple(tmp_path, [[clip_xml("a", 86400, 24)]])
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_too_many_members_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(drt_reader, "MAX_MEMBERS", 1)
    path = simple(tmp_path, [[]])
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_traversal_member_ignored(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    path = make_drt(work, {
        "../evil.xml": "<x/>",
        SEQ: seq_xml([[clip_xml("a", 86400, 24)]]),
    })
    assert len(read_drt_clips(path)) == 1
    assert not (tmp_path / "evil.xml").exists()
    assert sorted(p.name for p in work.iterdir()) == ["t.drt"]


def test_empty_timeline(tmp_path):
    assert read_drt_clips(simple(tmp_path, [[]])) == []


REAL_TEST = Path("C:/Users/huzai/Downloads/PROJECT_VOICELINES_TEST.drt")
REAL_FINAL = Path("C:/Users/huzai/Downloads/PROJECT_VOICELINES_FINAL.drt")


@pytest.mark.skipif(not (REAL_TEST.exists() and REAL_FINAL.exists()),
                    reason="real .drt files not present")
def test_real_files_if_present():
    test, final = read_drt_clips(REAL_TEST), read_drt_clips(REAL_FINAL)
    assert (len(test), len(final)) == (67, 134)
    for clips in (test, final):
        assert len({c.recording_file for c in clips}) == len(clips)
        first = clips[0]
        assert first.recording_file == "New Recording 208.m4a"
        assert first.start_seconds == 0.0
        assert first.duration_seconds == 18.666667
    assert {c.track for c in test} <= set(range(1, 7))  # raw index: video track is 0
    assert {c.track for c in final} <= set(range(1, 10))
    for clips in (test, final):
        counts = {}
        for c in clips:
            counts[c.track] = counts.get(c.track, 0) + 1
        print(dict(sorted(counts.items())))
