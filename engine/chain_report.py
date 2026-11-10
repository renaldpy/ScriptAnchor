"""
engine/chain_report.py

Review report for the chain timeline (D13, D15 option C, D19, D20, D25, D26).
Pure: no I/O, clock, randomness or global state. It RETURNS text; the runner
writes it. Inputs are never mutated.

likely_best_take(result, confidence_by_recording) -> dict[str, bool]
    Informational only (D15 option C): never moves or removes a clip.
    Stacked takes are placed clips in result.clips whose script ranges
    (master_first_word..master_last_word, clips where either is None are
    skipped) overlap AND whose timeline spans overlap (strictly, by more than
    SPAN_TOLERANCE), grouped as connected components. In a group of >= 2
    clips exactly one is True: the highest confidence, ties -> smallest
    recording_file. Recordings with no confidence are ineligible; a group
    with no eligible clip flags none. Every other clip maps to False. One
    key per clip in result.clips.

format_report(result, evidence, previous_starts=None, best_takes=None) -> str
    Deterministic plain text. Header block always; then, each only when it
    has content: UNKNOWN RECORDINGS, IGNORED STRAY SEGMENTS, BREAKS, WARNINGS,
    LIKELY BEST TAKES (only when best_takes given), MOVED SINCE PREVIOUS RUN
    (only when previous_starts given).
"""

from collections.abc import Mapping, Sequence

from engine.chain_timeline import ChainResult
from engine.recording_evidence import RecordingEvidence
from utils.models import AudioClipPlan

SPAN_TOLERANCE = 0.001
MOVED_TOLERANCE = 0.001
BEST_TAKE_NOTE = (
    "This flag is informational only and moves no clip; "
    "every take stays where it was placed (D15)."
)


def _stacked(a: AudioClipPlan, b: AudioClipPlan) -> bool:
    if None in (a.master_first_word, a.master_last_word,
                b.master_first_word, b.master_last_word):
        return False
    script = (a.master_first_word <= b.master_last_word
              and b.master_first_word <= a.master_last_word)
    span = (a.timeline_start < b.timeline_end - SPAN_TOLERANCE
            and b.timeline_start < a.timeline_end - SPAN_TOLERANCE)
    return script and span


def _components(clips: Sequence[AudioClipPlan]) -> list[list[AudioClipPlan]]:
    parent = list(range(len(clips)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(clips)):
        for j in range(i + 1, len(clips)):
            if _stacked(clips[i], clips[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list[AudioClipPlan]] = {}
    for i, c in enumerate(clips):
        groups.setdefault(find(i), []).append(c)
    return list(groups.values())


def likely_best_take(
    result: ChainResult, confidence_by_recording: Mapping[str, float]
) -> dict[str, bool]:
    flags = {c.recording_file: False for c in result.clips}
    for group in _components(result.clips):
        if len(group) < 2:
            continue
        eligible = [c.recording_file for c in group
                    if c.recording_file in confidence_by_recording]
        if eligible:
            best = min(eligible,
                       key=lambda n: (-confidence_by_recording[n], n))
            flags[best] = True
    return flags


def _num(value: float) -> str:
    return f"{value:.3f}"


def _header(result: ChainResult) -> list[str]:
    return [
        "CHAIN TIMELINE REVIEW REPORT",
        f"placed clips: {len(result.clips)}",
        f"unknown recordings: {len(result.unknown_entries)}",
        f"breaks: {len(result.breaks)}",
        f"warnings: {len(result.warnings)}",
    ]


def _unknown_section(result: ChainResult) -> list[str]:
    lines: list[str] = []
    for entry in sorted(result.unknown_entries, key=lambda e: e.recording_file):
        lines.append(f"  {entry.recording_file}: {entry.reason}")
        spans = sorted(entry.candidates,
                       key=lambda c: (c.first_word, c.last_word, c.score))
        for c in spans:
            lines.append(f"    words {c.first_word}-{c.last_word} "
                         f"(score {_num(c.score)})")
    return lines


def _ignored_section(evidence: Sequence[RecordingEvidence]) -> list[str]:
    return [
        f"  {e.recording_file}: segments "
        + ", ".join(str(s) for s in sorted(e.ignored_segments))
        for e in sorted(evidence, key=lambda e: e.recording_file)
        if e.ignored_segments
    ]


def _breaks_section(result: ChainResult) -> list[str]:
    return [
        f"  at {_num(b.timeline_time)} s: "
        f"words {b.first_missing_word}-{b.last_missing_word} not recorded"
        for b in result.breaks
    ]


def _best_take_section(best_takes: Mapping[str, bool]) -> list[str]:
    names = sorted(n for n, flagged in best_takes.items() if flagged)
    return [f"  {n}" for n in names] + [BEST_TAKE_NOTE]


def _current_starts(result: ChainResult) -> dict[str, float]:
    return {c.recording_file: c.timeline_start
            for c in (*result.clips, *result.unknown_clips)}


def _moved_section(
    result: ChainResult, previous: Mapping[str, float]
) -> list[str]:
    current = _current_starts(result)
    lines: list[tuple[str, str]] = []
    for name, start in current.items():
        if name not in previous:
            lines.append((name, f"  {name}: new at {_num(start)}"))
        elif abs(start - previous[name]) > MOVED_TOLERANCE:
            lines.append((name, f"  {name}: moved from "
                                f"{_num(previous[name])} to {_num(start)}"))
    for name in previous:
        if name not in current:
            lines.append((name, f"  {name}: removed (was at "
                                f"{_num(previous[name])})"))
    return [text for _, text in sorted(lines)]


def _section(title: str, lines: Sequence[str]) -> list[str]:
    return ["", title, *lines] if lines else []


def format_report(
    result: ChainResult,
    evidence: Sequence[RecordingEvidence],
    previous_starts: Mapping[str, float] | None = None,
    best_takes: Mapping[str, bool] | None = None,
) -> str:
    lines = _header(result)
    lines += _section("UNKNOWN RECORDINGS", _unknown_section(result))
    lines += _section("IGNORED STRAY SEGMENTS", _ignored_section(evidence))
    lines += _section("BREAKS", _breaks_section(result))
    lines += _section("WARNINGS", [f"  {w}" for w in result.warnings])
    if best_takes is not None:
        lines += _section("LIKELY BEST TAKES", _best_take_section(best_takes))
    if previous_starts is not None:
        lines += _section("MOVED SINCE PREVIOUS RUN",
                          _moved_section(result, previous_starts))
    return "\n".join(lines) + "\n"
