"""Chain timeline: roots, takes, joins and breaks (D12, D13, D15, D16, D28 part 1).

Pure module: plain data in, plain data out (no I/O, clock, randomness or
global state).  Every clip covers its whole file (D1).

Rules:

1. Usable anchors of a recording are its ``Anchor`` objects whose
   ``master_word`` is in ``evidence.anchored_words`` (stray-segment anchors
   never create false shared words, D20).  If a master word has several
   anchors the one with the smallest ``recording_time`` is kept.
2. A recording is UNKNOWN when its evidence status is not ``"placed"``, when
   it has no usable anchors (this includes a placed fragment whose
   ``anchored_words`` is empty: no anchors means no shared-word evidence, so
   it is never guessed, D2) unless a person decided its position (13), or
   when its duration is not positive.  It is also unknown when it must join
   but cannot (see 5 and 13).  One warning per unknown recording:
   ``"<name>: unknown, <reason>"``.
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
   (butt-join by default; see 9).  A recording without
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
9. Tightening (D28, optional, default off): ``tighten_pause`` p must be None
   or >= 0 (else ValueError).  It applies to JOINS only; takes stay fixed by
   shared-word alignment.  With predecessor P: ``tightened = round(P.start +
   P.speech_end + p - B.speech_start, 3)`` and the join start is
   ``min(butt_join_start, tightened)``: tightening only shortens the
   speech-to-speech gap, never lengthens it.  Files may overlap in their
   silent edges only.  If P has no spoken interval (``speech_end <=
   speech_start``) the join stays a butt-join.
10. Speech guard (D28, always on): after B's start is computed, every placed
   recording O that shares NO usable master word with B is checked (related
   recordings are exempt).  If the spoken intervals ``[start + speech_start,
   start + speech_end]`` overlap by more than ``SPEECH_OVERLAP_TOLERANCE``,
   B moves later to ``max(O.start + O.speech_end) - B.speech_start`` over the
   conflicting O, rounded to 3 decimals; this repeats until no conflict (the
   start strictly increases; at most placed + 1 iterations, else a warning).
   One warning per moved recording: distance, recordings avoided, and whether
   it was a take (shared-word alignment given up) or a join.  A recording
   without a spoken interval neither moves nor blocks.
11. A break's time is the joined recording's FINAL start (after tightening
   and guard), then origin-shifted.  Later takes align against final starts.
12. Unknown recordings last (D16): after the origin shift the first unknown
   clip starts at the maximum ``timeline_end`` of the final placed clips (0.0
   when none is placed); each next one starts where the previous ends (back
   to back).  Order: ``order_key`` then ``recording_file`` (they have no script
   position).  Starts are rounded to 3 decimals.  A duration <= 0 is clamped
   to 0.0 (the clip still exists).  Unknown recordings never take part in
   alignment, joins, guard or breaks.  ``unknown_entries`` parallels
   ``unknown_clips`` and carries the reason text of the warning, the tied
   candidates of the evidence (D19) and ``evidence_span``: the evidence's
   (first_word, last_word) when both are set, i.e. a position the chain
   could not use (None otherwise).  Clips keep ``reason="unknown"``.
13. Decision-placed joins (D25, D2): a recording whose evidence comes from a
   person's position decision (``from_decision``), with status placed and
   first/last word set, but NO usable anchors, is never aligned as a take
   and never becomes the root.  It is placed as a join by script position
   exactly as in 5, 6, 9, 10 and 11 (predecessor rule, butt-join or
   tightening, speech guard, breaks), with the warning ``"<name>: placed by
   a person's decision at words A-B; no matched word lies there, joined
   after <predecessor> by script position"`` (``word A`` when A == B).  Only
   the script position is used, so no timing is invented.  With no
   predecessor it is unknown with a reason naming the decision.  A decision
   WITH usable anchors is handled like any other placed recording.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from engine.audio_clip_planner import PLACED_REASON, make_clip
from engine.recording_evidence import (
    STATUS_PLACED,
    CandidateSpan,
    RecordingEvidence,
)
from engine.recording_placement import Anchor
from utils.models import AudioClipPlan

UNKNOWN_REASON = "unknown"
ROUND_DIGITS = 3
SPEECH_OVERLAP_TOLERANCE = 0.001
NOTHING_TO_FOLLOW_TEXT = "no placed recording ends before its first script word (nothing to follow)"
NO_FIRST_WORD_TEXT = "no first script word, so it cannot join a placed recording"
NO_USABLE_ANCHORS_TEXT = "no usable anchors (no shared-word evidence)"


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
class UnknownEntry:
    recording_file: str
    reason: str
    candidates: tuple[CandidateSpan, ...]
    evidence_span: Optional[tuple[int, int]] = None


@dataclass(frozen=True)
class ChainResult:
    clips: tuple[AudioClipPlan, ...]
    unknown_clips: tuple[AudioClipPlan, ...]
    breaks: tuple[TimelineBreak, ...]
    warnings: tuple[str, ...]
    unknown_entries: tuple[UnknownEntry, ...] = ()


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


def words_text(first: int, last: int) -> str:
    """'word N' for a single word, else 'words A-B'."""
    return f"word {first}" if first == last else f"words {first}-{last}"


def _is_decision_join(item: ChainInput, times: dict[int, float]) -> bool:
    """A person's position with no usable anchor: joined by script position."""
    ev = item.evidence
    return (ev.from_decision and ev.status == STATUS_PLACED and not times
            and ev.first_word is not None and ev.last_word is not None)


def _unknown_reason(item: ChainInput, times: dict[int, float]) -> Optional[str]:
    if item.evidence.status != STATUS_PLACED:
        return f"evidence status is {item.evidence.status!r}"
    if not times and not _is_decision_join(item, times):
        return NO_USABLE_ANCHORS_TEXT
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


def _unknown_clip(item: ChainInput, start: float) -> AudioClipPlan:
    ev = item.evidence
    return make_clip(
        ev.recording_file, start, max(item.duration, 0.0), UNKNOWN_REASON, None,
        ev.first_word, ev.last_word, item.transcript_file,
    )


def _evidence_span(item: ChainInput) -> Optional[tuple[int, int]]:
    first, last = item.evidence.first_word, item.evidence.last_word
    if first is None or last is None:
        return None
    return (first, last)


def _unknown_outputs(
    unknown: Sequence[tuple[ChainInput, str]], first_start: float
) -> tuple[tuple[AudioClipPlan, ...], tuple[UnknownEntry, ...]]:
    """Unknown clips back to back from first_start, in (order_key, name) order."""
    ordered = sorted(
        unknown, key=lambda u: (u[0].order_key, u[0].evidence.recording_file))
    clips: list[AudioClipPlan] = []
    entries: list[UnknownEntry] = []
    start = first_start
    for item, reason in ordered:
        clip = _unknown_clip(item, round(start, ROUND_DIGITS))
        clips.append(clip)
        entries.append(UnknownEntry(
            item.evidence.recording_file, reason, item.evidence.candidates,
            _evidence_span(item)))
        start = clip.timeline_end
    return tuple(clips), tuple(entries)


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


def _spoken(item: ChainInput, start: float) -> Optional[tuple[float, float]]:
    if item.speech_end <= item.speech_start:
        return None
    return (start + item.speech_start, start + item.speech_end)


def _tightened_join_start(
    pred: ChainInput, pred_start: float, item: ChainInput, pause: Optional[float]
) -> float:
    butt = round(pred_start + pred.duration, ROUND_DIGITS)
    if pause is None or _spoken(pred, pred_start) is None:
        return butt
    tight = round(
        pred_start + pred.speech_end + pause - item.speech_start, ROUND_DIGITS
    )
    return min(butt, tight)


def _conflicts(
    spoken: tuple[float, float],
    times: dict[int, float],
    others: Sequence[tuple[ChainInput, dict[int, float], float]],
) -> list[tuple[str, float]]:
    """(name, spoken end) of unrelated placed recordings overlapping speech."""
    found: list[tuple[str, float]] = []
    for other, other_times, other_start in others:
        theirs = _spoken(other, other_start)
        if theirs is None or times.keys() & other_times.keys():
            continue
        if min(spoken[1], theirs[1]) - max(spoken[0], theirs[0]) > SPEECH_OVERLAP_TOLERANCE:
            found.append((other.evidence.recording_file, theirs[1]))
    return found


def _guard(
    item: ChainInput,
    times: dict[int, float],
    start: float,
    others: Sequence[tuple[ChainInput, dict[int, float], float]],
) -> tuple[float, list[str], bool]:
    """Move item later until no unrelated speech overlaps; (start, avoided, capped)."""
    avoided: list[str] = []
    for _ in range(len(others) + 1):
        spoken = _spoken(item, start)
        found = _conflicts(spoken, times, others) if spoken else []
        if not found:
            return start, avoided, False
        moved = round(max(end for _, end in found) - item.speech_start, ROUND_DIGITS)
        avoided += [n for n, _ in found if n not in avoided]
        if moved <= start:
            return start, avoided, False
        start = moved
    return start, avoided, True


def _guard_warnings(
    name: str, before: float, after: float, avoided: Sequence[str],
    is_take: bool, capped: bool,
) -> list[str]:
    if not avoided:
        return []
    kind = ("take, its shared-word alignment was given up" if is_take
            else "join")
    text = (f"{name}: moved {after - before:.3f} s later to avoid speech of "
            f"{', '.join(avoided)} ({kind})")
    out = [text]
    if capped:
        out.append(f"{name}: speech guard stopped at its iteration cap")
    return out


def _initial_start(
    item: ChainInput,
    times: dict[int, float],
    refs: Sequence[tuple[dict[int, float], float]],
    placed_items: Sequence[ChainInput],
    starts: dict[str, float],
    pause: Optional[float],
) -> tuple[float, bool, Optional[ChainInput], Optional[str]]:
    """(start, is_take, join predecessor, unknown reason) before the guard."""
    if not refs:
        return 0.0, False, None, None
    aligned = _align(times, refs)
    if aligned is not None:
        return aligned, True, None, None
    if item.evidence.first_word is None:
        return 0.0, False, None, NO_FIRST_WORD_TEXT
    pred = _predecessor(item, placed_items, starts)
    if pred is None:
        return 0.0, False, None, NOTHING_TO_FOLLOW_TEXT
    start = _tightened_join_start(pred, starts[pred.evidence.recording_file], item, pause)
    return start, False, pred, None


@dataclass(frozen=True)
class _Placement:
    start: float = 0.0
    is_take: bool = False
    pred: Optional[ChainInput] = None
    reason: Optional[str] = None
    note: Optional[str] = None


def _decision_placement(
    item: ChainInput,
    placed_items: Sequence[ChainInput],
    starts: dict[str, float],
    pause: Optional[float],
) -> _Placement:
    """Join a decision-placed recording without anchors by script position."""
    ev = item.evidence
    span = words_text(ev.first_word, ev.last_word)
    pred = _predecessor(item, placed_items, starts)
    if pred is None:
        return _Placement(reason=(
            f"placed by a person's decision at {span}, but {NOTHING_TO_FOLLOW_TEXT}"))
    start = _tightened_join_start(pred, starts[pred.evidence.recording_file], item, pause)
    note = (f"{ev.recording_file}: placed by a person's decision at {span}; no "
            f"matched word lies there, joined after {pred.evidence.recording_file} "
            f"by script position")
    return _Placement(start, False, pred, None, note)


def _placement(
    item: ChainInput,
    times: dict[int, float],
    refs: Sequence[tuple[dict[int, float], float]],
    placed_items: Sequence[ChainInput],
    starts: dict[str, float],
    pause: Optional[float],
) -> _Placement:
    """Start before the guard, or the reason the recording is unknown."""
    reason = _unknown_reason(item, times)
    if reason is not None:
        return _Placement(reason=reason)
    if _is_decision_join(item, times):
        return _decision_placement(item, placed_items, starts, pause)
    raw, is_take, pred, reason = _initial_start(
        item, times, refs, placed_items, starts, pause)
    return _Placement(raw, is_take, pred, reason)


def build_chain_timeline(
    inputs: Sequence[ChainInput], settings: ChainSettings
) -> ChainResult:
    pause = settings.tighten_pause
    if pause is not None and pause < 0:
        raise ValueError(f"tighten_pause must be None or >= 0, got {pause}")
    placed_items: list[ChainInput] = []
    refs: list[tuple[dict[int, float], float]] = []
    others: list[tuple[ChainInput, dict[int, float], float]] = []
    starts: dict[str, float] = {}
    raw_breaks: list[tuple[float, int, int]] = []
    unknown: list[tuple[ChainInput, str]] = []
    warnings: list[str] = []
    for item in sorted(inputs, key=_order_key):
        name = item.evidence.recording_file
        times = _usable_times(item)
        place = _placement(item, times, refs, placed_items, starts, pause)
        if place.reason is not None:
            unknown.append((item, place.reason))
            warnings.append(f"{name}: unknown, {place.reason}")
            continue
        if place.note is not None:
            warnings.append(place.note)
        start, avoided, capped = _guard(item, times, place.start, others)
        warnings += _guard_warnings(name, place.start, start, avoided,
                                    place.is_take, capped)
        if place.pred is not None:
            raw_breaks += _breaks_for(place.pred, item, start)
        placed_items.append(item)
        starts[name] = start
        refs.append((times, start))
        others.append((item, times, start))
    return _result(placed_items, starts, raw_breaks, unknown, warnings)


def _result(
    placed_items: Sequence[ChainInput],
    starts: dict[str, float],
    raw_breaks: Sequence[tuple[float, int, int]],
    unknown: Sequence[tuple[ChainInput, str]],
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
    last_end = max((c.timeline_end for c in clips), default=0.0)
    unknown_clips, entries = _unknown_outputs(unknown, last_end)
    return ChainResult(
        tuple(clips), unknown_clips, tuple(breaks), tuple(warnings), entries)
