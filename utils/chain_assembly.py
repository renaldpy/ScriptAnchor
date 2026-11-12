"""Pure assembly helpers for run_chain_timeline.py (Task 15).

Plain data in, plain data out: no file reads or writes, no clock. The runner
does all I/O (pickles, file creation times, JSON) and passes the results in.

Identifiers: engine data and clips use ``Recording.recording_file`` exactly as
stored (e.g. ``RECORDINGS\\New Recording 211.m4a``). Human-facing files
(decisions, chain_starts.json, --previous-run) use the bare file name; the
runner translates with one ``bare_to_full_map`` table.

Candidate spans (CandidateSpan from Candidate): ``Candidate.start`` equals
``Evidence.master_position - Evidence.offset`` for every evidence item in the
real data (7022 of 7022), so it is the master word aligned with the segment's
first word. A Candidate has no end. The end is taken from the candidate's
own evidence: the last master word covered by any of its n-grams,
``max(master_position + ngram_size - 1)``. This describes the words that
actually matched. ``start + word_count - 1`` (the fallback, used only when a
candidate has no evidence) only assumes the segment's length: for 262
("I can be bold.", 4 words, 1 matching word) it produced the 4-word sentence
269-272 and placed the fragment on text it does not contain (D2).

Recording order (``order_ranks``) is NOT cosmetic. It comes from the audio
files' creation times, then the natural name. chain_timeline uses it as the
processing-order tie-break when two recordings share a first script word,
so it chooses the root and the reference take that later takes align to.
Measured on the real data: ranking by name instead of creation time changes
99 of 134 starts (median 0.44 s, at most 2.05 s) and the timeline end from
1497.483 s to 1499.446 s. Copying RECORDINGS/ (which can reset creation times) can
therefore move takes. tests/test_chain_runner.py verifies the effect exists.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import TypeVar

from engine.chain_timeline import ChainInput, ChainResult
from engine.recording_evidence import (
    CandidateSpan,
    EvidenceSettings,
    RecordingEvidence,
    SegmentEvidence,
    build_evidence,
)
from engine.recording_placement import Anchor, is_usable_segment_alignment
from engine.track_assignment import assign_tracks
from utils.io import transcript_path
from utils.models import (
    AudioClipPlan,
    Candidate,
    Decision,
    MultitrackTimelinePlan,
    Recording,
    SegmentAlignment,
)

V = TypeVar("V")
MATCH_OPERATION = "MATCH"
START_DECIMALS = 3
ROLE_PLACED = "placed"
ROLE_UNKNOWN = "unknown"
_NUMBER = re.compile(r"(\d+)")


# ------------------------------------------------------------------ names


def bare_name(recording_file: str) -> str:
    """File name without directories, for Windows or POSIX separators."""
    return PurePosixPath(recording_file.replace("\\", "/")).name


def bare_to_full_map(recording_files: Iterable[str]) -> dict[str, str]:
    """bare name -> full recording_file; two files with one bare name raise."""
    table: dict[str, str] = {}
    for full in recording_files:
        bare = bare_name(full)
        if bare in table and table[bare] != full:
            raise ValueError(
                f"two recordings share the file name {bare!r}: "
                f"{table[bare]!r} and {full!r}"
            )
        table[bare] = full
    return table


def to_full_keys(
    mapping: Mapping[str, V], bare_to_full: Mapping[str, str]
) -> dict[str, V]:
    """Translate bare-name keys to full names; unknown names are kept as given."""
    return {bare_to_full.get(name, name): value for name, value in mapping.items()}


def natural_name_key(name: str) -> tuple:
    """Sort key on the stem: numbers compare numerically, '211' < '211(1)' < '212'."""
    stem = PurePosixPath(bare_name(name)).stem.lower()
    parts = _NUMBER.split(stem)
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts))


def order_ranks(
    recording_files: Iterable[str], creation_times: Mapping[str, float]
) -> dict[str, int]:
    """Rank 0..n-1 by (creation time, missing = 0.0; natural name; bare name).

    The rank decides processing order among recordings with the same first
    script word, so it affects take positions (module docstring).
    """
    ordered = sorted(
        recording_files,
        key=lambda n: (creation_times.get(n, 0.0), natural_name_key(n), bare_name(n), n),
    )
    return {name: rank for rank, name in enumerate(ordered)}


# ------------------------------------------------------------------ evidence


def matched_master_words(alignment: object) -> tuple[int, ...]:
    """master_index of the MATCH steps of an Alignment's traceback."""
    return tuple(
        step.master_index
        for step in alignment.traceback
        if step.operation == MATCH_OPERATION
        and step.master_index is not None
        and step.master_index >= 0
    )


def candidate_span(candidate: Candidate, word_count: int) -> CandidateSpan:
    """Span of a candidate; the end comes from its evidence (module docstring)."""
    start = candidate.start
    if candidate.evidence:
        last = max(e.master_position + e.ngram_size - 1 for e in candidate.evidence)
    else:
        last = start + word_count - 1
    return CandidateSpan(start, max(start, last), candidate.score)


def build_segment_evidence(
    recording: Recording,
    segment_alignments: Mapping[int, SegmentAlignment],
    alignments: Mapping[int, object],
) -> tuple[SegmentEvidence, ...]:
    """One SegmentEvidence per segment with a usable SegmentAlignment, audio order.

    "Usable" is the same ``is_usable_segment_alignment`` check that decides
    which segments give anchors, so evidence and anchors never disagree.
    """
    out: list[SegmentEvidence] = []
    for segment in recording.segments:
        seg_alignment = segment_alignments.get(segment.id)
        if seg_alignment is None or not is_usable_segment_alignment(seg_alignment):
            continue
        alignment = alignments.get(segment.id)
        words = matched_master_words(alignment) if alignment is not None else ()
        spans = tuple(
            candidate_span(c, seg_alignment.word_count)
            for c in seg_alignment.top_candidates
        )
        out.append(SegmentEvidence(segment.id, words, seg_alignment.confidence, spans))
    return tuple(out)


def build_all_evidence(
    recording_files: Sequence[str],
    segments: Mapping[str, Sequence[SegmentEvidence]],
    sentence_ranges: Sequence[tuple[int, int]],
    decisions: Mapping[str, Decision],
    settings: EvidenceSettings = EvidenceSettings(),
) -> dict[str, RecordingEvidence]:
    """Evidence per recording (full names); a decision overrides (D25)."""
    return {
        name: build_evidence(
            name, segments.get(name, ()), sentence_ranges, settings,
            override=decisions.get(name),
        )
        for name in recording_files
    }


# ------------------------------------------------------------------ chain inputs


def speech_interval(recording: Recording) -> tuple[float, float]:
    """(min start, max end) of words with both timestamps; (0, 0) when none."""
    timed = [
        (w.start, w.end)
        for s in recording.segments for w in s.words
        if w.start is not None and w.end is not None
    ]
    if not timed:
        return 0.0, 0.0
    return min(t[0] for t in timed), max(t[1] for t in timed)


def build_chain_inputs(
    recordings: Sequence[Recording],
    evidence: Mapping[str, RecordingEvidence],
    anchors: Mapping[str, Sequence[Anchor]],
    ranks: Mapping[str, int],
) -> tuple[ChainInput, ...]:
    """One ChainInput per recording, in the given order.

    ``evidence`` and ``ranks`` must have an entry for every recording (KeyError
    otherwise); a recording without anchors gets none. The rank becomes
    ``order_key``; speech start/end come from ``speech_interval``.
    """
    inputs: list[ChainInput] = []
    for recording in recordings:
        name = recording.recording_file
        speech_start, speech_end = speech_interval(recording)
        inputs.append(ChainInput(
            evidence=evidence[name],
            anchors=tuple(anchors.get(name, ())),
            duration=recording.duration,
            speech_start=speech_start,
            speech_end=speech_end,
            order_key=float(ranks[name]),
            transcript_file=transcript_path(name),
        ))
    return tuple(inputs)


def assign_chain_tracks(
    clips: Sequence[AudioClipPlan],
    unknown_clips: Sequence[AudioClipPlan],
    ranks: Mapping[str, int],
) -> MultitrackTimelinePlan:
    """Tracks with recording order (rank) as the tie-break for equal starts (D15)."""
    return assign_tracks(
        clips, unknown_clips, order_key=lambda clip: ranks[clip.recording_file]
    )


# ------------------------------------------------------------------ report data


def confidence_by_recording(
    evidence: Sequence[RecordingEvidence],
    segments: Mapping[str, Sequence[SegmentEvidence]],
) -> dict[str, float]:
    """Word-weighted mean confidence over each recording's winning region."""
    result: dict[str, float] = {}
    for ev in evidence:
        ignored = set(ev.ignored_segments)
        region = [
            s for s in segments.get(ev.recording_file, ())
            if s.matched_words and s.segment_id not in ignored
        ]
        weight = sum(len(s.matched_words) for s in region)
        if weight:
            total = sum(s.confidence * len(s.matched_words) for s in region)
            result[ev.recording_file] = total / weight
    return result


def _entry_metadata(
    role: str, best: bool, ev: RecordingEvidence | None,
    reason: str | None, tied: Sequence[CandidateSpan],
    span: tuple[int, int] | None = None,
) -> dict[str, object]:
    return {
        "role": role,
        "likely_best_take": best,
        "ignored_segments": list(ev.ignored_segments) if ev is not None else [],
        "unknown_reason": reason,
        "tied_candidates": [[c.first_word, c.last_word, c.score] for c in tied],
        "evidence_span": list(span) if span is not None else None,
    }


def clip_metadata(
    result: ChainResult,
    evidence: Mapping[str, RecordingEvidence],
    best_takes: Mapping[str, bool],
) -> dict[str, dict[str, object]]:
    """JSON-serialisable chain metadata for every clip, placed and unknown (D24)."""
    meta = {
        c.recording_file: _entry_metadata(
            ROLE_PLACED, bool(best_takes.get(c.recording_file, False)),
            evidence.get(c.recording_file), None, (),
        )
        for c in result.clips
    }
    for entry in result.unknown_entries:
        meta[entry.recording_file] = _entry_metadata(
            ROLE_UNKNOWN, False, evidence.get(entry.recording_file),
            entry.reason, entry.candidates, entry.evidence_span,
        )
    return meta


def chain_starts(result: ChainResult) -> dict[str, float]:
    """bare name -> timeline start (3 decimals) of every clip, sorted keys."""
    starts = {
        bare_name(c.recording_file): round(c.timeline_start, START_DECIMALS)
        for c in (*result.clips, *result.unknown_clips)
    }
    return dict(sorted(starts.items()))


def parse_previous_run(data: object, source: str) -> dict[str, float]:
    """Validate a --previous-run JSON value: object of bare name -> finite number."""
    if not isinstance(data, dict):
        raise ValueError(
            f"previous-run file {source}: top level must be an object, "
            f"got {type(data).__name__}"
        )
    starts: dict[str, float] = {}
    for name, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"previous-run file {source}: start of {name!r} must be a number, "
                f"got {value!r}"
            )
        if not math.isfinite(value):
            raise ValueError(
                f"previous-run file {source}: start of {name!r} must be finite, "
                f"got {value!r}"
            )
        starts[name] = float(value)
    return starts


# ------------------------------------------------------------------ run notes

FALLBACK_TOLERANCE = 0.001
ORDER_NOTE = (
    "Positions of takes depend on the recording order, which comes from the "
    "audio files' creation time (then the file name); copying RECORDINGS can "
    "change creation times and so move takes."
)
FALLBACK_LABEL = "possibly fallback duration (ffprobe failed?)"
ZERO_LENGTH_LABEL = "zero-length file, not exported"
NAME_ORDER_NOTE = (
    "creation time is unavailable on this platform; recordings were ordered "
    "by file name (name order)"
)
REPROBED_LABEL = "duration re-probed (ffprobe had failed once)"
FALLBACK_FAILURE = (
    "ffprobe failed or is unavailable; clips would be too short (whole-file rule)"
)
MAX_LISTED_NAMES = 10


def fallback_end(recording: Recording) -> float:
    """What engine/recording_loader uses as duration when ffprobe fails."""
    ends = [w.end for s in recording.segments for w in s.words if w.end is not None]
    if ends:
        return max(ends)
    return max((s.end for s in recording.segments), default=0.0)


def possible_fallback_durations(recordings: Sequence[Recording]) -> tuple[str, ...]:
    """Bare names whose duration equals the loader's fallback (last word end).

    A probed file normally runs past its last word (breath, silence), so an
    exact match suggests ffprobe failed and the clip would be cut short (D1).
    """
    return tuple(bare_name(r.recording_file) for r in recordings
                 if has_fallback_duration(r))


def has_fallback_duration(recording: Recording) -> bool:
    """True when duration equals the loader's ffprobe fallback (last word end)."""
    return abs(recording.duration - fallback_end(recording)) <= FALLBACK_TOLERANCE


def check_decision_ranges(decisions: Mapping[str, Decision], word_count: int) -> None:
    """Every decided word must be a master word, 0..word_count-1 (ValueError)."""
    allowed = f"0..{word_count - 1}"
    for name, decision in decisions.items():
        for key in ("first_word", "last_word"):
            value = getattr(decision, key)
            if value is not None and not 0 <= value < word_count:
                raise ValueError(
                    f"decision for {name!r}: {key} {value} is outside the master "
                    f"script (allowed {allowed})"
                )


def build_notes(
    fallback_names: Sequence[str],
    unknown_previous: Sequence[str],
    reprobed: Sequence[str] = (),
    zero_length: Sequence[str] = (),
    name_order: bool = False,
) -> tuple[str, ...]:
    """Lines for the runner's NOTES block (and the console)."""
    count = f"{FALLBACK_LABEL}: {len(fallback_names)}"
    notes = [ORDER_NOTE]
    if name_order:
        notes.append(NAME_ORDER_NOTE)
    notes.append(count + (f": {', '.join(fallback_names)}" if fallback_names else ""))
    if zero_length:
        notes.append(f"{ZERO_LENGTH_LABEL}: {', '.join(zero_length)}")
    if reprobed:
        notes.append(f"{REPROBED_LABEL}: {', '.join(reprobed)}")
    if unknown_previous:
        notes.append(
            "previous-run names that are not current recordings (kept, reported "
            f"as removed): {', '.join(unknown_previous)}"
        )
    return tuple(notes)


def split_zero_length(
    unknown_clips: Sequence[AudioClipPlan],
) -> tuple[tuple[AudioClipPlan, ...], tuple[str, ...]]:
    """(clips to export, bare names of zero-length clips left out of the export).

    A file of length <= 0 cannot become a clip in the export (the export plan
    rejects it), so it stays a listed unknown recording in the report only.
    """
    kept = tuple(c for c in unknown_clips if c.source_end - c.source_start > 0)
    dropped = tuple(bare_name(c.recording_file) for c in unknown_clips
                    if c.source_end - c.source_start <= 0)
    return kept, dropped


def with_durations(
    recordings: Sequence[Recording], durations: Mapping[str, float]
) -> tuple[Recording, ...]:
    """Copies of recordings with the given durations (full names); others unchanged."""
    return tuple(
        dataclasses.replace(r, duration=durations[r.recording_file])
        if r.recording_file in durations else r
        for r in recordings
    )


def _listed(names: Sequence[str]) -> str:
    shown = ", ".join(names[:MAX_LISTED_NAMES])
    extra = len(names) - MAX_LISTED_NAMES
    return shown + (f", and {extra} more" if extra > 0 else "")


def fallback_failure_message(names: Sequence[str], total: int) -> str:
    """Error text when re-probing could not fix fallback durations (D1)."""
    if len(names) == total:
        scope = (f"all {total} recordings are affected; check that ffprobe is "
                 f"installed and on PATH")
    else:
        scope = f"{len(names)} of {total} recordings are affected"
    return (f"{FALLBACK_FAILURE}: {scope}: {_listed(list(names))}. "
            f"Re-run with --allow-fallback-durations to export them anyway.")
