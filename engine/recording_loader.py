"""
engine/recording_loader.py

load raw WhisperX results (Meta/Raw_Results/*.json)
into an in-memory Recording -> RecordingSegment -> RecordingWord
representation, preserving exact word-level timestamps.

No alignment. No candidate generation. No master-script logic. No
sentence windows. No DaVinci logic. No optimization. The raw JSON
remains the source of truth -- these dataclasses are a read-only view
over it, not a new persistent database (nothing here is pickled).

============================================================
IMPORTANT: segment id alignment with SegmentMetadata
============================================================
RecordingSegment.id is meant to be the SAME id as the corresponding
SegmentMetadata.id, so the two representations can be joined by id
later (timing data <-> canonical/alignment data for the same
segment).

============================================================
FIX: word POSITIONS must be preserved, not compacted
============================================================
canonical_mapping (built from segment text, see
engine/segment_builder.py / utils/canonical_pipeline.py) stores raw
word POSITIONS -- e.g. "dollars is raw index 9" -- assuming index N
here lines up with index N in the original WhisperX per-word JSON
array. If a word with no start/end timestamp were simply dropped
(as this module used to do), every later index in this segment's
RecordingSegment.words would silently shift down by one, and every
canonical_mapping entry pointing past that word would then resolve
to the WRONG word -- wrong but plausible-looking, not a crash.

Spelled-out numbers ("one", "million") are disproportionately likely
to trigger this, since WhisperX's forced alignment fails on short/
rare tokens more often than on common words -- this is why
number-containing segments were the common denominator of the
misalignment, not a bug in the number-expansion logic itself.

Fix: a word missing start/end now gets a PLACEHOLDER RecordingWord
(start=None, end=None) at its original index, instead of being
dropped. This keeps every later index stable. Downstream code that
uses these words as timing anchors (engine/recording_placement.py)
is responsible for skipping any RecordingWord with start/end None --
see that module's _collect_word_level_anchors() -- rather than this
loader silently deciding "no timestamp" means "doesn't exist."
"""

import json
from pathlib import Path

from utils.io import probe_duration
from utils.models import Recording, RecordingSegment, RecordingWord


def _validate_raw(raw: dict, path: str) -> None:
    if "audio_file" not in raw:
        raise ValueError(f"{path}: missing top-level 'audio_file'")

    if "segments" not in raw or not isinstance(raw["segments"], list):
        raise ValueError(f"{path}: missing or non-list top-level 'segments'")

    for i, segment in enumerate(raw["segments"]):
        for key in ("start", "end", "text", "words"):
            if key not in segment:
                raise ValueError(
                    f"{path}: segment {i} missing required key '{key}'"
                )
        if not isinstance(segment["words"], list):
            raise ValueError(f"{path}: segment {i}'s 'words' is not a list")


def _load_words(segment: dict, path: str, segment_index: int) -> list[RecordingWord]:
    """
    Returns one RecordingWord per entry in the raw JSON's 'words'
    array, in the SAME order, at the SAME index -- this positional
    correspondence is load-bearing (see module docstring). A word
    missing start/end becomes a placeholder (start=None, end=None)
    rather than being omitted, so canonical_mapping's raw-index
    references never silently point at the wrong word.
    """
    words = []

    for j, w in enumerate(segment["words"]):
        if "word" not in w:
            raise ValueError(
                f"{path}: segment {segment_index} word {j} missing 'word'"
            )

        if "start" not in w or "end" not in w:
            print(
                f"  *** WARNING: {path} segment {segment_index} word {j} "
                f"({w.get('word')!r}) has no start/end timestamp "
                f"(WhisperX word-alignment likely failed for this word) "
                f"-- kept as an untimed placeholder to preserve index "
                f"positions, but carries no timing evidence ***"
            )
            words.append(
                RecordingWord(
                    word=w["word"],
                    start=None,
                    end=None,
                    score=w.get("score"),
                    speaker=w.get("speaker"),
                )
            )
            continue

        words.append(
            RecordingWord(
                word=w["word"],
                start=w["start"],
                end=w["end"],
                score=w.get("score"),
                speaker=w.get("speaker"),
            )
        )

    return words


def load_recording(raw_result_path: str, id_offset: int = 0) -> Recording:
    """
    Load one recording's raw WhisperX JSON into a Recording.

    `id_offset` is the id the FIRST segment in this file should
    receive; subsequent segments get id_offset + 1, + 2, etc.
    Defaults to 0 for standalone use (e.g. inspecting one recording in
    isolation) -- load_all_recordings() supplies the correct offset
    per file so ids line up with SegmentMetadata across the whole
    Raw_Results directory (see the module docstring's caveat).
    """

    with open(raw_result_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    _validate_raw(raw, raw_result_path)

    recording_file = raw["audio_file"]

    segments = []
    for i, segment in enumerate(raw["segments"]):
        segments.append(
            RecordingSegment(
                id=id_offset + i,
                recording_file=recording_file,
                start=segment["start"],
                end=segment["end"],
                text=segment["text"].strip(),
                words=_load_words(segment, raw_result_path, i),
                speaker=segment.get("speaker"),
            )
        )

    return Recording(
        recording_file=recording_file,
        segments=segments,
        duration=_media_duration(recording_file, segments),
    )


def _media_duration(recording_file: str, segments: list[RecordingSegment]) -> float:
    """
    The real file length via ffprobe. The last timed word's end is only
    a fallback: it cuts off trailing silence/breath (measured 1.2s
    median, up to 6.3s, on this project's recordings), which would
    export a truncated clip instead of the whole file.
    """
    probed = probe_duration(recording_file)
    if probed is not None:
        return probed

    word_ends = [w.end for s in segments for w in s.words if w.end is not None]
    fallback = max(word_ends) if word_ends else max((s.end for s in segments), default=0.0)
    print(
        f"  [warn] ffprobe could not read {recording_file!r}; using last "
        f"word end ({fallback:.3f}s) as its duration -- the tail may be cut."
    )
    return fallback


def load_all_recordings(raw_results_dir: str) -> list[Recording]:
    """
    Load every recording under `raw_results_dir`, in the same sorted
    filename order build_segment_metadata.py uses, with segment ids
    assigned by one running counter across every file -- so
    RecordingSegment.id matches SegmentMetadata.id for the same
    segment (see the module docstring's sanity check and its caveat).
    """

    recordings = []
    id_counter = 0

    for path in sorted(Path(raw_results_dir).glob("*.json")):
        recording = load_recording(str(path), id_offset=id_counter)
        recordings.append(recording)
        id_counter += len(recording.segments)

    return recordings