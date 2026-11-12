"""Tests for the read-only DaVinci Resolve .drt reader."""
import copy
import os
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


@pytest.mark.parametrize("bad", ["abc", "1_0", " ", "1.5"])
def test_non_integer_frames_rejected(tmp_path, bad):
    path = simple(tmp_path, [[clip_xml("odd.m4a", bad, 24)]])
    with pytest.raises(ValueError, match="odd.m4a"):
        read_drt_clips(path)


def _with_decl(inner, body="<r/>"):
    return f"<?xml version='1.0'?>{inner}{body}"


@pytest.mark.parametrize("doctype", ["<!DOCTYPE r>", "<!DocType r>"])
def test_doctype_rejected(tmp_path, doctype):
    path = make_drt(tmp_path, {SEQ: _with_decl(doctype)})
    with pytest.raises(ValueError, match="t.drt.*DOCTYPE"):
        read_drt_clips(path)


@pytest.mark.parametrize("entity", ["<!ENTITY a 'b'>", "<!EnTiTy a 'b'>"])
def test_entity_rejected(tmp_path, entity):
    path = make_drt(tmp_path, {SEQ: _with_decl("", f"<r>{entity}</r>")})
    with pytest.raises(ValueError, match="t.drt.*ENTITY"):
        read_drt_clips(path)


def test_doctype_with_entity_rejected(tmp_path):
    path = make_drt(tmp_path, {SEQ: _with_decl("<!DOCTYPE r [<!ENTITY a 'b'>]>")})
    with pytest.raises(ValueError, match="t.drt.*forbidden"):
        read_drt_clips(path)


def test_malformed_xml_rejected(tmp_path):
    path = make_drt(tmp_path, {SEQ: "<a><b></a>"})
    with pytest.raises(ValueError, match="t.drt"):
        read_drt_clips(path)


def test_declared_size_over_cap_rejected(tmp_path, monkeypatch):
    path = simple(tmp_path, [[clip_xml("a", 86400, 24)]])
    size = len(seq_xml([[clip_xml("a", 86400, 24)]]))
    monkeypatch.setattr(drt_reader, "MAX_MEMBER_BYTES", size - 1)
    with pytest.raises(ValueError, match="t.drt.*too large"):
        read_drt_clips(path)


def test_real_content_over_cap_rejected(tmp_path, monkeypatch):
    xml = seq_xml([[clip_xml("a", 86400, 24)]])
    path = simple(tmp_path, [[clip_xml("a", 86400, 24)]])
    monkeypatch.setattr(drt_reader, "MAX_MEMBER_BYTES", len(xml) - 1)
    # Lie about size in the central directory so only the read bound can catch it.
    real_infolist = zipfile.ZipFile.infolist

    def lying(self):
        infos = [copy.copy(i) for i in real_infolist(self)]
        for info in infos:
            info.file_size = 1
        return infos

    monkeypatch.setattr(zipfile.ZipFile, "infolist", lying)
    with pytest.raises(ValueError, match="t.drt.*too large"):
        read_drt_clips(path)


def test_too_many_members_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(drt_reader, "MAX_MEMBERS", 1)
    path = simple(tmp_path, [[]])
    with pytest.raises(ValueError, match="t.drt.*too many"):
        read_drt_clips(path)


def test_nested_track_clips_counted_once(tmp_path):
    xml = ("<r><Sm2TiTrack><Sm2TiAudioClip><Name>x</Name><Start>86400</Start>"
           "<Duration>24</Duration></Sm2TiAudioClip>"
           "<Sm2TiTrack><Sm2TiAudioClip><Name>y</Name><Start>86400</Start>"
           "<Duration>24</Duration></Sm2TiAudioClip></Sm2TiTrack></Sm2TiTrack></r>")
    got = read_drt_clips(make_drt(tmp_path, {SEQ: xml}))
    assert [(c.recording_file, c.track) for c in got] == [("x", 0), ("y", 1)]


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), float("-inf"), 0, -1])
def test_non_finite_or_nonpositive_fps_rejected(tmp_path, fps):
    with pytest.raises(ValueError, match="fps"):
        read_drt_clips(simple(tmp_path, [[]]), fps=fps)


def test_nested_seqcontainer_path_ignored(tmp_path):
    xml = seq_xml([[clip_xml("a", 86400, 24)]])
    path = make_drt(tmp_path, {"SeqContainer/sub/x.xml": xml, SEQ: xml})
    assert len(read_drt_clips(path)) == 1


def test_non_ascii_digits_rejected(tmp_path):
    path = simple(tmp_path, [[clip_xml("odd.m4a", "١٠", 24)]])
    with pytest.raises(ValueError, match="odd.m4a"):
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


DRT_DIR_ENV = "WHISPERX_DRT_DIR"  # folder holding the editor's two .drt files


def _counts(clips):
    counts = {}
    for c in clips:
        counts[c.track] = counts.get(c.track, 0) + 1
    return dict(sorted(counts.items()))


def _real_files() -> tuple[Path, Path]:
    folder = os.environ.get(DRT_DIR_ENV)
    if not folder:
        pytest.skip(f"set {DRT_DIR_ENV} to the folder holding the editor's "
                    f".drt files to run this test")
    real_test = Path(folder) / "PROJECT_VOICELINES_TEST.drt"
    real_final = Path(folder) / "PROJECT_VOICELINES_FINAL.drt"
    if not (real_test.exists() and real_final.exists()):
        pytest.skip(f"real .drt files not present in {DRT_DIR_ENV}={folder}")
    return real_test, real_final


def test_real_files_if_present():
    real_test, real_final = _real_files()
    test, final = read_drt_clips(real_test), read_drt_clips(real_final)
    assert (len(test), len(final)) == (67, 134)
    for clips in (test, final):
        assert len({c.recording_file for c in clips}) == len(clips)
        first = clips[0]
        assert first.recording_file == "New Recording 208.m4a"
        assert first.start_seconds == 0.0
        assert first.duration_seconds == 18.666667
    assert {c.track for c in test} <= set(range(1, 7))  # raw index: video track is 0
    assert {c.track for c in final} <= set(range(1, 10))
    assert _counts(test) == {1: 28, 2: 19, 3: 11, 4: 7, 5: 1, 6: 1}
    assert _counts(final) == {1: 55, 2: 38, 3: 18, 4: 12, 5: 3, 6: 3, 7: 2, 8: 2, 9: 1}
