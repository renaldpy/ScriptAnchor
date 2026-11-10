"""Rule scoring for any timeline (D11, design 3.3).

Pure module: plain data in, counts out (no I/O, clock, randomness or global
state).  It only COUNTS how well a timeline follows the five D11 rules plus
unrelated-speech overlaps (D28); it never decides pass/fail and never compares
absolute positions with another timeline (D9).

Interfaces (controller rulings, binding)::

    @dataclass(frozen=True)
    class ScoredClip:
        recording_file: str; start: float; end: float; is_unknown: bool = False

    @dataclass(frozen=True)
    class RecordingFacts:
        first_word: int | None; last_word: int | None
        anchors: Mapping[int, float]   # usable master word -> time in file (s)
        speech_start: float; speech_end: float   # relative to the file start
        duration: float

    @dataclass(frozen=True)
    class RuleSettings:
        take_tolerance: float = 0.5; join_tolerance: float = 0.5
        speech_overlap_tolerance: float = 0.05; duration_tolerance: float = 0.05
        tighten_pause: float | None = None

    @dataclass(frozen=True)
    class RuleScores:
        placed_or_listed; unaccounted; script_order_breaks; takes_aligned;
        takes_total; joins_on_time; joins_total; whole_files;
        unrelated_speech_overlaps

    score_timeline(clips, facts, all_recordings, settings=RuleSettings())

Definitions: "placed clips" are clips with ``is_unknown`` False whose
recording has facts; clips without facts are skipped by every rule except the
listed/unaccounted counts.  Placed clips are ordered by absolute speech start
(``start + speech_start``; a recording without a spoken interval uses its file
start), ties by recording_file.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoredClip:
    recording_file: str
    start: float
    end: float
    is_unknown: bool = False


@dataclass(frozen=True)
class RecordingFacts:
    first_word: int | None
    last_word: int | None
    anchors: Mapping[int, float]
    speech_start: float
    speech_end: float
    duration: float


@dataclass(frozen=True)
class RuleSettings:
    take_tolerance: float = 0.5
    join_tolerance: float = 0.5
    speech_overlap_tolerance: float = 0.05
    duration_tolerance: float = 0.05
    tighten_pause: float | None = None


@dataclass(frozen=True)
class RuleScores:
    placed_or_listed: int
    unaccounted: int
    script_order_breaks: int
    takes_aligned: int
    takes_total: int
    joins_on_time: int
    joins_total: int
    whole_files: bool
    unrelated_speech_overlaps: int


@dataclass(frozen=True)
class _Placed:
    clip: ScoredClip
    facts: RecordingFacts
    words: frozenset[int]

    @property
    def has_speech(self) -> bool:
        return self.facts.speech_end > self.facts.speech_start

    @property
    def sort_pos(self) -> float:
        offset = self.facts.speech_start if self.has_speech else 0.0
        return self.clip.start + offset


def _validate(settings: RuleSettings) -> None:
    for name in ("take_tolerance", "join_tolerance",
                 "speech_overlap_tolerance", "duration_tolerance"):
        value = getattr(settings, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    pause = settings.tighten_pause
    if pause is not None and (not math.isfinite(pause) or pause < 0):
        raise ValueError(f"tighten_pause must be None or >= 0, got {pause!r}")


def _place(clips: Sequence[ScoredClip],
           facts: Mapping[str, RecordingFacts]) -> list:
    placed = [
        _Placed(c, facts[c.recording_file],
                frozenset(facts[c.recording_file].anchors))
        for c in clips
        if not c.is_unknown and c.recording_file in facts
    ]
    return sorted(placed, key=lambda p: (p.sort_pos, p.clip.recording_file))


def _count_order_breaks(placed: Sequence[_Placed]) -> int:
    seq = [p for p in placed
           if p.facts.first_word is not None and p.facts.last_word is not None]
    return sum(1 for a, b in zip(seq, seq[1:])
               if b.facts.last_word < a.facts.first_word)


def _count_takes(placed: Sequence[_Placed], tol: float) -> tuple:
    total = aligned = 0
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            common = a.words & b.words
            if not common:
                continue
            total += 1
            w = min(common)
            gap = (a.clip.start + a.facts.anchors[w]) - (
                b.clip.start + b.facts.anchors[w])
            aligned += abs(gap) <= tol
    return aligned, total


def _predecessor(b: _Placed, earlier: Sequence[_Placed]):
    first = b.facts.first_word
    if first is None:
        return None
    cands = [p for p in earlier
             if p.facts.last_word is not None and p.facts.last_word < first]
    if not cands:
        return None
    return max(cands, key=lambda p: (p.facts.last_word, p.clip.end))


def _join_on_time(b: _Placed, p: _Placed, s: RuleSettings) -> bool:
    if abs(b.clip.start - p.clip.end) <= s.join_tolerance:
        return True
    if s.tighten_pause is None or not (b.has_speech and p.has_speech):
        return False
    gap = (b.clip.start + b.facts.speech_start) - (
        p.clip.start + p.facts.speech_end)
    return abs(gap - s.tighten_pause) <= s.join_tolerance


def _count_joins(placed: Sequence[_Placed], s: RuleSettings) -> tuple:
    total = on_time = 0
    earlier: list = []
    for b in placed:
        shares = any(not b.words.isdisjoint(p.words) for p in earlier)
        pred = _predecessor(b, earlier) if not shares else None
        earlier.append(b)
        if pred is None:
            continue
        total += 1
        on_time += _join_on_time(b, pred, s)
    return on_time, total


def _spoken(p: _Placed) -> tuple:
    return (p.clip.start + p.facts.speech_start,
            p.clip.start + p.facts.speech_end)


def _count_overlaps(placed: Sequence[_Placed], tol: float) -> int:
    spoken = [p for p in placed if p.has_speech]
    count = 0
    for i, a in enumerate(spoken):
        a_lo, a_hi = _spoken(a)
        for b in spoken[i + 1:]:
            if a.words & b.words:
                continue
            b_lo, b_hi = _spoken(b)
            count += (min(a_hi, b_hi) - max(a_lo, b_lo)) > tol
    return count


def _whole_files(clips: Sequence[ScoredClip],
                 facts: Mapping[str, RecordingFacts], tol: float) -> bool:
    return all(
        abs((c.end - c.start) - facts[c.recording_file].duration) <= tol
        for c in clips if c.recording_file in facts
    )


def score_timeline(
    clips: Sequence[ScoredClip],
    facts: Mapping[str, RecordingFacts],
    all_recordings: Collection[str],
    settings: RuleSettings = RuleSettings(),
) -> RuleScores:
    """Count how well ``clips`` follow the D11 rules (counts only)."""
    _validate(settings)
    wanted = set(all_recordings)
    listed = len(wanted & {c.recording_file for c in clips})
    placed = _place(clips, facts)
    aligned, takes_total = _count_takes(placed, settings.take_tolerance)
    on_time, joins_total = _count_joins(placed, settings)
    return RuleScores(
        placed_or_listed=listed,
        unaccounted=len(wanted) - listed,
        script_order_breaks=_count_order_breaks(placed),
        takes_aligned=aligned,
        takes_total=takes_total,
        joins_on_time=on_time,
        joins_total=joins_total,
        whole_files=_whole_files(clips, facts, settings.duration_tolerance),
        unrelated_speech_overlaps=_count_overlaps(
            placed, settings.speech_overlap_tolerance),
    )
