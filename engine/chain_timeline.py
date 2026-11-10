"""Chain timeline: roots, takes, joins and breaks (D12, D13, D15, D16, D28 part 1).

Pure module: plain data in, plain data out (no I/O, clock, randomness or
global state).  Every clip covers its whole file (D1).

Rule implemented in this step (controller rulings, binding):

1. Usable anchors of a recording are its ``Anchor`` objects whose
   ``master_word`` is in ``evidence.anchored_words`` (stray-segment anchors
   never create false shared words, D20).  If a master word has several
   anchors the one with the smallest ``recording_time`` is kept.
2. A recording is UNKNOWN when its evidence status is not ``"placed"``, when
   it has no usable anchors (this includes a placed fragment whose
   ``anchored_words`` is empty: no anchors means no shared-word evidence, so
   it is never guessed, D2), or when its duration is not positive.  It is
   also unknown when it must join but cannot (see 5).  Unknown clips get a PROVISIONAL
   ``timeline_start`` of 0.0; a later step puts them after the last placed
   clip (D16).  One warning per unknown recording.
3. Processing order is ``evidence.first_word``, then ``order_key``, then
   ``recording_file``.  The first usable recording in that order is the ROOT
   and starts at 0.0.
4. Take alignment: a later recording B is aligned against the earliest
   processed placed recording A that shares a usable master word with B.  With
   w the smallest master word usable in both, ``B.start = A.start + A.time(w) -
   B.time(w)``.  The reference is always earlier in processing order, so there
   are no reference loops.  Values are rounded to 3 decimals.
5. Join (D12): a recording that shares no usable master word with any placed
   recording is a JOIN.  Its predecessor P is chosen among placed recordings
   with ``P.evidence.last_word < B.evidence.first_word`` (both not None): the
   one with the largest ``last_word`` (script-nearest); ties go to the latest
   file end (start + duration).  ``B.start = round(P.start + P.duration, 3)``
   (butt-join; tightening is a later step).  A recording without
   ``first_word`` cannot join, and neither can one that nothing precedes: both
   are unknown with a reason.  References for later take alignment are all
   placed recordings in processing order, joined ones included.
6. Breaks (D13): for a join only, if ``P.last_word + 1 <= B.first_word - 1`` a
   ``TimelineBreak(B.start, P.last_word + 1, B.first_word - 1)`` is emitted.
   Adjacent words emit none; takes emit none.  No time is added to the
   timeline for skipped words (D12).
7. Origin shift: if the smallest start is negative, all placed clips and all
   break times are shifted by the same amount so the smallest start is
   exactly 0.0.  A non-negative minimum is left alone.
8. ``clips`` are sorted by (timeline_start, recording_file); ``breaks`` by
   (timeline_time, first_missing_word).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from engine.audio_clip_planner import PLACED_REASON, make_clip
from engine.recording_evidence import STATUS_PLACED, RecordingEvidence
from engine.recording_placement import Anchor
from utils.models import AudioClipPlan

UNKNOWN_REASON = "unknown"
ROUND_DIGITS = 3
NOTHING_TO_FOLLOW_TEXT = "no placed recording ends before its first script word (nothing to follow)"
NO_FIRST_WORD_TEXT = "no first script word, so it cannot join a placed recording"


@dataclass(frozen=True)
class TimelineBreak:
    timeline_time: float
    first_missing_word: int
    last_missing_word: int


@dataclass(frozen=True)
class ChainInput:
    evidence: RecordingEvidence
    anchors: tuple[Anchor, ...]
    duration: float
    speech_start: float
    speech_end: float
    order_key: float
    transcript_file: str


@dataclass(frozen=True)
class ChainSettings:
    tighten_pause: Optional[float] = None


@dataclass(frozen=True)
class ChainResult:
    clips: tuple[AudioClipPlan, ...]
    unknown_clips: tuple[AudioClipPlan, ...]
    breaks: tuple[TimelineBreak, ...]
    warnings: tuple[str, ...]


def _usable_times(item: ChainInput) -> dict[int, float]:
    allowed = set(item.evidence.anchored_words)
    times: dict[int, float] = {}
    for anchor in item.anchors:
        if anchor.master_word not in allowed:
            continue
        known = times.get(anchor.master_word)
        if known is None or anchor.recording_time < known:
            times[anchor.master_word] = anchor.recording_time
    return times


def _order_key(item: ChainInput) -> tuple[float, float, str]:
    first = item.evidence.first_word
    rank = float("inf") if first is None else float(first)
    return (rank, item.order_key, item.evidence.recording_file)


def _unknown_reason(item: ChainInput, times: dict[int, float]) -> Optional[str]:
    if item.evidence.status != STATUS_PLACED:
        return f"evidence status is {item.evidence.status!r}"
    if not times:
        return "no usable anchors (no shared-word evidence)"
    if item.duration <= 0:
        return "file duration is not positive"
    return None


def _align(
    times: dict[int, float],
    placed: Sequence[tuple[dict[int, float], float]],
) -> Optional[float]:
    """Start of a recording against the earliest placed sharer, or None."""
    for ref_times, ref_start in placed:
        shared = times.keys() & ref_times.keys()
        if shared:
            word = min(shared)
            return round(ref_start + ref_times[word] - times[word], ROUND_DIGITS)
    return None


def _unknown_clip(item: ChainInput) -> AudioClipPlan:
    ev = item.evidence
    # Provisional start 0.0: a later step places unknown clips after the last
    # placed clip (D16).
    return make_clip(
        ev.recording_file, 0.0, item.duration, UNKNOWN_REASON, None,
        ev.first_word, ev.last_word, item.transcript_file,
    )


def _placed_clip(item: ChainInput, start: float) -> AudioClipPlan:
    ev = item.evidence
    return make_clip(
        ev.recording_file, start, item.duration, PLACED_REASON, None,
        ev.first_word, ev.last_word, item.transcript_file,
    )


def _shift_delta(starts: dict[str, float]) -> float:
    lowest = min(starts.values(), default=0.0)
    return -lowest if lowest < 0 else 0.0


def _predecessor(
    item: ChainInput, placed: Sequence[ChainInput], starts: dict[str, float]
) -> Optional[ChainInput]:
    """Script-nearest placed recording ending before item; ties: latest file end."""
    first = item.evidence.first_word
    best: Optional[ChainInput] = None
    best_key: tuple[int, float] = (0, 0.0)
    for cand in placed:
        last = cand.evidence.last_word
        if last is None or first is None or last >= first:
            continue
        key = (last, starts[cand.evidence.recording_file] + cand.duration)
        if best is None or key > best_key:
            best, best_key = cand, key
    return best


def _breaks_for(
    pred: ChainInput, item: ChainInput, start: float
) -> list[tuple[float, int, int]]:
    first_missing = (pred.evidence.last_word or 0) + 1
    last_missing = (item.evidence.first_word or 0) - 1
    if first_missing > last_missing:
        return []
    return [(start, first_missing, last_missing)]


def build_chain_timeline(
    inputs: Sequence[ChainInput], settings: ChainSettings
) -> ChainResult:
    placed_items: list[ChainInput] = []
    refs: list[tuple[dict[int, float], float]] = []
    starts: dict[str, float] = {}
    raw_breaks: list[tuple[float, int, int]] = []
    unknown: list[AudioClipPlan] = []
    warnings: list[str] = []
    for item in sorted(inputs, key=_order_key):
        name = item.evidence.recording_file
        times = _usable_times(item)
        reason = _unknown_reason(item, times)
        start = 0.0  # the root; later recordings are aligned or joined below
        if reason is None and refs:
            aligned = _align(times, refs)
            if aligned is not None:
                start = aligned
            elif item.evidence.first_word is None:
                reason = NO_FIRST_WORD_TEXT
            else:
                pred = _predecessor(item, placed_items, starts)
                if pred is None:
                    reason = NOTHING_TO_FOLLOW_TEXT
                else:
                    pred_end = starts[pred.evidence.recording_file] + pred.duration
                    start = round(pred_end, ROUND_DIGITS)
                    raw_breaks += _breaks_for(pred, item, start)
        if reason is not None:
            unknown.append(_unknown_clip(item))
            warnings.append(f"{name}: unknown, {reason}")
            continue
        placed_items.append(item)
        starts[name] = start
        refs.append((times, start))
    return _result(placed_items, starts, raw_breaks, unknown, warnings)


def _result(
    placed_items: Sequence[ChainInput],
    starts: dict[str, float],
    raw_breaks: Sequence[tuple[float, int, int]],
    unknown: Sequence[AudioClipPlan],
    warnings: Sequence[str],
) -> ChainResult:
    delta = _shift_delta(starts)
    final = {n: round(v + delta, ROUND_DIGITS) for n, v in starts.items()}
    clips = sorted(
        (_placed_clip(i, final[i.evidence.recording_file]) for i in placed_items),
        key=lambda c: (c.timeline_start, c.recording_file),
    )
    breaks = sorted(
        (TimelineBreak(round(t + delta, ROUND_DIGITS), f, l) for t, f, l in raw_breaks),
        key=lambda b: (b.timeline_time, b.first_missing_word),
    )
    return ChainResult(tuple(clips), tuple(unknown), tuple(breaks), tuple(warnings))
