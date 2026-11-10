"""Read-only reader for DaVinci Resolve ``.drt`` timeline archives.

A ``.drt`` is an untrusted ZIP of XML. Members are read in memory only,
nothing is extracted or executed, and only ``SeqContainer/*.xml`` is parsed.
"""
from __future__ import annotations

import os
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass

MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 1000
SEQ_PREFIX = "SeqContainer/"
FORBIDDEN_XML = ("<!entity", "<!doctype")
DECIMALS = 6


@dataclass(frozen=True)
class EditorClip:
    recording_file: str
    track: int
    start_seconds: float
    duration_seconds: float


def _is_seq_member(name: str) -> bool:
    return (name.startswith(SEQ_PREFIX) and name.endswith(".xml")
            and ".." not in name.split("/") and "\\" not in name)


def _load_sequence_xml(path: str) -> str:
    """Return the text of the single SeqContainer XML member."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_MEMBERS:
                raise ValueError(f"{path}: too many archive members ({len(infos)})")
            for info in infos:
                if info.file_size > MAX_MEMBER_BYTES:
                    raise ValueError(f"{path}: member too large: {info.filename}")
            seq = [i for i in infos if _is_seq_member(i.filename)]
            if len(seq) != 1:
                raise ValueError(
                    f"{path}: expected exactly one SeqContainer/*.xml, found {len(seq)}")
            with zf.open(seq[0]) as fh:
                data = fh.read(MAX_MEMBER_BYTES + 1)
    except (zipfile.BadZipFile, OSError, RuntimeError, EOFError) as exc:
        raise ValueError(f"{path}: not a readable .drt archive ({exc})") from exc
    if len(data) > MAX_MEMBER_BYTES:
        raise ValueError(f"{path}: member too large: {seq[0].filename}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: timeline XML is not UTF-8") from exc
    if any(token in text.lower() for token in FORBIDDEN_XML):
        raise ValueError(f"{path}: forbidden XML construct (DOCTYPE/ENTITY)")
    return text


def _parse_frames(text: str | None, field: str, clip: str, path: str) -> int:
    if text is None:
        raise ValueError(f"{path}: clip {clip!r} is missing <{field}>")
    try:
        return int(text.split("|", 1)[0].strip())
    except ValueError as exc:
        raise ValueError(
            f"{path}: clip {clip!r} has non-integer <{field}> {text!r}") from exc


def _clip_from_element(el: ET.Element, track: int, fps: float,
                       origin_frames: int, path: str) -> EditorClip:
    name = el.findtext("Name")
    if not name:
        raise ValueError(f"{path}: a clip on track {track} is missing <Name>")
    start = _parse_frames(el.findtext("Start"), "Start", name, path)
    duration = _parse_frames(el.findtext("Duration"), "Duration", name, path)
    return EditorClip(
        recording_file=name,
        track=track,
        start_seconds=round((start - origin_frames) / fps, DECIMALS),
        duration_seconds=round(duration / fps, DECIMALS),
    )


def read_drt_clips(path: str | os.PathLike[str], fps: float = 24.0,
                   origin_frames: int = 86400) -> list[EditorClip]:
    """Return every audio clip on the timeline, sorted by start, track, name."""
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    path_str = os.fspath(path)
    if not os.path.isfile(path_str):
        raise FileNotFoundError(f"drt file not found: {path_str}")
    text = _load_sequence_xml(path_str)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"{path_str}: malformed timeline XML ({exc})") from exc
    clips = [
        _clip_from_element(el, index, fps, origin_frames, path_str)
        for index, track in enumerate(root.iter("Sm2TiTrack"))
        for el in track.iter("Sm2TiAudioClip")
    ]
    return sorted(clips, key=lambda c: (c.start_seconds, c.track, c.recording_file))
