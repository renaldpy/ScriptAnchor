"""Phase 1 exports whole, unsliced recordings (see the phase 1 spec)."""

import json

import engine.otio_export as otio_export
import engine.recording_loader as recording_loader
from engine.otio_export import build_otio_timeline
from engine.phase1_timeline import RecordingInput, build_phase1_timeline
from engine.recording_placement import Anchor
from engine.timeline_export import build_export_plan
from utils.io import transcript_path
from utils.models import (
    AudioClipPlan,
    MultitrackTimelinePlan,
    RecordingAlignment,
    TimelineExportSettings,
    TimelineTrackPlan,
)

# Real file lengths; each recording's last word ends 2s before this.
REAL_DURATIONS = {"take_a.m4a": 10.0, "take_b.m4a": 8.0}
WORDS_PER_SECOND = 2.0


def _write_raw(tmp_path, name, last_word_end):
    audio = tmp_path / name
    audio.write_bytes(b"")  # build_otio_timeline only checks existence
    raw = {
        "audio_file": str(audio),
        "segments": [{
            "start": 0.5, "end": last_word_end, "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.5, "end": 1.0},
                {"word": "world", "start": 1.2, "end": last_word_end},
            ],
        }],
    }
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    raw_path = raw_dir / f"{name}.json"
    raw_path.write_text(json.dumps(raw), encoding="utf-8")
    return str(audio), str(raw_path)


def _anchors_starting_at(start: float) -> tuple[Anchor, ...]:
    """Enough anchors, at a steady rate, to measure a rate and place a
    recording whose file begins at timeline second `start`."""
    first_word = max(0, int(start * WORDS_PER_SECOND) + 1)
    return tuple(
        Anchor(
            master_word=word,
            recording_time=word / WORDS_PER_SECOND - start,
            weight=1.0,
        )
        for word in range(first_word, first_word + 40)
    )


def test_clips_span_full_file_and_carry_master_range(tmp_path, monkeypatch):
    by_name = {}
    for name, real in REAL_DURATIONS.items():
        by_name[name] = _write_raw(tmp_path, name, last_word_end=real - 2.0)

    real_by_path = {audio: REAL_DURATIONS[n] for n, (audio, _) in by_name.items()}
    monkeypatch.setattr(recording_loader, "probe_duration", real_by_path.get)
    monkeypatch.setattr(otio_export, "RECORDINGS_DIR", tmp_path.resolve())

    recordings = recording_loader.load_all_recordings(str(tmp_path / "raw"))
    a, b = (by_name[n][0] for n in REAL_DURATIONS)
    alignments = {
        a: RecordingAlignment(a, first_word=598, last_word=650, matched_segments=1, confidence=0.9, coverage=1.0),
        b: RecordingAlignment(b, first_word=605, last_word=645, matched_segments=1, confidence=0.5, coverage=1.0),
    }
    # Both recordings start within each other's span, so they overlap.
    inputs = [
        RecordingInput(
            recording=recording,
            recording_alignment=alignments[recording.recording_file],
            anchors=_anchors_starting_at(start),
            transcript_file=transcript_path(recording.recording_file),
        )
        for recording, start in zip(recordings, [300.0, 302.0])
    ]

    timeline = build_phase1_timeline(inputs)
    export = build_export_plan(timeline.plan, TimelineExportSettings(fps=25.0, timeline_name="t"))
    otio_timeline = build_otio_timeline(export)

    clips = {c.recording_file: c for t in export.tracks for c in t.clips}
    assert len(clips) == 2  # one entry per whole recording, nothing dropped
    assert clips[a].source_start_seconds == 0.0
    assert clips[a].source_end_seconds == 10.0  # real length, not last word (8.0)
    assert clips[b].source_end_seconds == 8.0
    assert (clips[a].master_first_word, clips[a].master_last_word) == (598, 650)
    assert clips[a].transcript_file.endswith("take_a.txt")
    assert {clips[a].track_index, clips[b].track_index} == {0, 1}

    otio_clips = [c for t in otio_timeline.tracks for c in t.find_clips()]
    meta = next(c for c in otio_clips if c.name == "take_b.m4a").metadata["whisperx_alignment"]
    assert (meta["master_first_word"], meta["master_last_word"], meta["role"]) == (605, 645, "placed")


def test_otio_positions_do_not_drift_from_frame_rounding(tmp_path, monkeypatch):
    # Back-to-back clips whose boundaries fall mid-frame: source and
    # timeline durations round to different frame counts, which used to
    # shift every later clip on the track in the written .otio.
    monkeypatch.setattr(otio_export, "RECORDINGS_DIR", tmp_path.resolve())
    starts, duration = [0.0, 8.02, 16.04], 8.02
    clips = []
    for i, start in enumerate(starts):
        audio = tmp_path / f"r{i}.m4a"
        audio.write_bytes(b"")
        clips.append(AudioClipPlan(
            recording_file=str(audio), source_start=0.0, source_end=duration,
            timeline_start=start, timeline_end=start + duration,
            source_duration=duration, timeline_duration=duration, segment_ids=[],
            confidence=None, reason="placed", master_first_word=i, master_last_word=i,
            transcript_file="",
        ))
    plan = MultitrackTimelinePlan(0.0, starts[-1] + duration, [TimelineTrackPlan(0, None, clips)])
    export = build_export_plan(plan, TimelineExportSettings(fps=25.0, timeline_name="t"))

    planned = [c.timeline_start_frame for c in export.tracks[0].clips]
    otio_timeline = build_otio_timeline(export)  # keep alive: clips only know their parent while it exists
    written = [c.range_in_parent().start_time.value for c in otio_timeline.tracks[0].find_clips()]
    assert written == planned


def test_duration_falls_back_to_last_word_when_unprobeable(tmp_path, monkeypatch):
    _, raw = _write_raw(tmp_path, "gone.m4a", last_word_end=4.5)
    monkeypatch.setattr(recording_loader, "probe_duration", lambda _: None)

    assert recording_loader.load_recording(raw).duration == 4.5
