"""
Evaluate the chain timeline against the editor's hand-edited timelines (Task 16).

Scores three timelines on the five D11 rules (engine/timeline_rules.py) under
ONE set of RecordingFacts built from the pipeline's data, exactly as the chain
runner sees it: (1) the editor's TEST .drt, (2) the editor's FINAL .drt,
(3) the new chain output (run_chain_timeline.build_outputs, default options:
fps 24, no tightening). Adds informational measurements (structure, track
order of stacked takes, joins, TEST contents, speech-guard moves, unknowns).

The file is longer than the usual 800-line ceiling on purpose: the
document's prose lives next to the numbers it reports, so one run regenerates
docs/evaluation.md whole, and the task allows no other new module.

Nothing here treats a position in the editor's files as a target (D9): the
editor's timeline is one subjective result. Numbers are counts and
distributions, never pass/fail.

USAGE (from the repository root):
    python tools/evaluate_against_editor.py --test TEST.drt --final FINAL.drt
        [--out docs/evaluation.md] [--placeholder-paths]

--test and --final are required (the editor's files live outside the
repository). --placeholder-paths writes "<path to ...>" in the document's
re-run command instead of the paths actually used, so no local path ends up
in a committed docs/evaluation.md.

Reads (read-only): the two .drt files (only through utils.drt_reader), Data/*.pkl,
Meta/Raw_Results, RECORDINGS/* (durations, creation times). Writes only the
--out path; prints the markdown otherwise.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_chain_timeline as rct  # noqa: E402
from engine.chain_timeline import ChainInput, _usable_times  # noqa: E402
from engine.timeline_rules import (  # noqa: E402
    RecordingFacts,
    RuleScores,
    RuleSettings,
    ScoredClip,
    _place,
    _predecessor,
    score_timeline,
)
from utils import chain_assembly as ca  # noqa: E402
from utils.drt_reader import EditorClip, read_drt_clips  # noqa: E402

TEST_PLACEHOLDER = "<path to PROJECT_VOICELINES_TEST.drt>"
FINAL_PLACEHOLDER = "<path to PROJECT_VOICELINES_FINAL.drt>"
DRT_FPS = 24.0
SPAN_TOLERANCE = 0.001          # same as engine/chain_report.py
SAME_START = 1e-6
JOIN_TOLERANCE = RuleSettings().join_tolerance
PAUSES = (0.25, 0.5, 1.0, 2.0, 3.0)
WITHIN = (0.5, 2.0, 5.0)
TOP_OUTLIERS = 10
DECILES = tuple(range(10, 100, 10))
TIMELINES = ("TEST", "FINAL", "new")
GUARD_RE = re.compile(
    r"^(?P<name>.+?): moved (?P<dist>[0-9.]+) s later to avoid speech of "
    r"(?P<others>.+) \((?P<kind>take, its shared-word alignment was given up|join)\)$"
)
TAKE_KIND = "take, its shared-word alignment was given up"
NEAR_MARGIN = 0.1               # "just misses" the butt-join tolerance
FAR_GAP = 10.0                  # further than this from the file end: not a join
TRIM_LIMIT = 0.5                # a clip this much shorter than its file is a clear trim
BIN = 0.5                       # histogram bin of signed start differences (s)
GROUP_GAP = 1.0                 # sorted differences further apart start a new group
NEAR_BUTT = "butt-join, within 0.1 s of the tolerance"
FAR_JOIN = "far from any join (e.g. parked at the end)"
NEITHER = "neither"
FRAME = 1 / 24                  # editor clip lengths are rounded to frames
PAUSE_FIT = "fits a pause of"


# ================================================================== data types


@dataclass(frozen=True)
class TimelineClip:
    recording_file: str
    start: float
    end: float
    track: Optional[int]
    is_unknown: bool = False


@dataclass(frozen=True)
class MappedClips:
    clips: tuple[TimelineClip, ...]
    unmatched: tuple[str, ...]


@dataclass(frozen=True)
class TrackOrderStats:
    pairs: int
    same_track: int
    lower_rank: int
    earlier_start: int
    both: int
    start_ties: int
    start_rule: int

    def fraction(self, field: str) -> float:
        return getattr(self, field) / self.pairs if self.pairs else 0.0


@dataclass(frozen=True)
class JoinGap:
    recording_file: str
    predecessor: str
    file_gap: float
    speech_gap: Optional[float]


@dataclass(frozen=True)
class JoinShares:
    total: int
    butt: int
    tightened: dict[float, int]
    speech_gaps: tuple[float, ...]


@dataclass(frozen=True)
class StartDiffStats:
    common: int
    median_offset: float
    median: float
    p90: float
    max: float
    within: dict[float, int]
    outliers: tuple[tuple[str, float, float, float], ...]
    raw_median: float
    raw_within: dict[float, int]
    histogram: tuple[tuple[float, int], ...]
    groups: int
    group_runs: int
    group_sizes: tuple[int, ...]
    group_centres: tuple[float, ...]


@dataclass(frozen=True)
class Run:
    present: bool
    count: int
    start_lo: float
    start_hi: float
    word_lo: Optional[int]
    word_hi: Optional[int]


@dataclass(frozen=True)
class TestContents:
    present: int
    absent: int
    same_start_and_track: int
    runs_by_time: tuple[Run, ...]
    runs_by_script: tuple[Run, ...]


@dataclass(frozen=True)
class GuardMove:
    recording: str
    distance: float
    avoided: tuple[str, ...]
    was_take: bool


@dataclass(frozen=True)
class Pipeline:
    facts: dict[str, RecordingFacts]
    ranks: dict[str, int]
    clips: tuple[TimelineClip, ...]
    warnings: tuple[str, ...]
    unknowns: tuple[tuple[str, str, tuple], ...]


@dataclass(frozen=True)
class Evaluation:
    total_recordings: int
    clip_counts: dict[str, int]
    track_counts: dict[str, int]
    ends: dict[str, float]
    scores: dict[str, RuleScores]
    pause_scores: dict[str, dict[float, RuleScores]]
    length_mismatches: dict[str, tuple[tuple[str, float, float], ...]]
    order_breaks: dict[str, tuple[tuple[str, str], ...]]
    unmatched: dict[str, tuple[str, ...]]
    structure: StartDiffStats
    track_order: dict[str, TrackOrderStats]
    joins: dict[str, JoinShares]
    off_joins: dict[str, tuple[JoinGap, ...]]
    test_contents: TestContents
    guard_moves: tuple[GuardMove, ...]
    unknowns: tuple[tuple[str, str, tuple], ...]
    track_ranges: dict[str, tuple[int, int]]
    stack_group_counts: dict[str, int]
    test_in_final: int


# ================================================================== pure parts


def map_editor_clips(editor: Sequence[EditorClip],
                     recording_files: Iterable[str]) -> MappedClips:
    """Editor clip names (bare) -> pipeline recording_file; others reported."""
    table = ca.bare_to_full_map(recording_files)
    clips: list[TimelineClip] = []
    unmatched: list[str] = []
    for e in editor:
        full = table.get(ca.bare_name(e.recording_file))
        if full is None:
            unmatched.append(e.recording_file)
            continue
        clips.append(TimelineClip(full, e.start_seconds,
                                  e.start_seconds + e.duration_seconds, e.track))
    return MappedClips(tuple(clips), tuple(unmatched))


def to_scored(clips: Iterable[TimelineClip]) -> tuple[ScoredClip, ...]:
    return tuple(ScoredClip(c.recording_file, c.start, c.end, c.is_unknown)
                 for c in clips)


def _script_overlap(a: RecordingFacts, b: RecordingFacts) -> bool:
    return a.first_word <= b.last_word and b.first_word <= a.last_word


def _span_overlap(a: TimelineClip, b: TimelineClip) -> bool:
    return a.start < b.end - SPAN_TOLERANCE and b.start < a.end - SPAN_TOLERANCE


def stacked_pairs(clips: Sequence[TimelineClip],
                  facts: Mapping[str, RecordingFacts]) -> list[tuple]:
    """Placed clips whose script ranges AND timeline spans overlap."""
    usable = sorted(
        (c for c in clips
         if not c.is_unknown and c.recording_file in facts
         and facts[c.recording_file].first_word is not None
         and facts[c.recording_file].last_word is not None),
        key=lambda c: (c.start, c.recording_file))
    pairs = []
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            if (_span_overlap(a, b)
                    and _script_overlap(facts[a.recording_file], facts[b.recording_file])):
                pairs.append((a, b))
    return pairs


def track_order_stats(pairs: Sequence[tuple], ranks: Mapping[str, int]) -> TrackOrderStats:
    """Which take gets the lower track: lower rank? earlier start? both?"""
    counted = same = rank = early = both = ties = start_rule = 0
    for a, b in pairs:
        if a.track == b.track:
            same += 1
            continue
        low, high = (a, b) if a.track < b.track else (b, a)
        counted += 1
        by_rank = ranks[low.recording_file] < ranks[high.recording_file]
        tie = abs(low.start - high.start) <= SAME_START
        by_start = not tie and low.start < high.start
        rank += by_rank
        early += by_start
        both += by_rank and by_start
        ties += tie
        start_rule += by_start or (tie and by_rank)
    return TrackOrderStats(counted, same, rank, early, both, ties, start_rule)


def join_gaps(clips: Sequence[ScoredClip],
              facts: Mapping[str, RecordingFacts]) -> list[JoinGap]:
    """The joins timeline_rules counts, with file and speech-to-speech gaps."""
    gaps: list[JoinGap] = []
    earlier: list = []
    for b in _place(clips, facts):
        shares = any(not b.words.isdisjoint(p.words) for p in earlier)
        pred = _predecessor(b, earlier) if not shares else None
        earlier.append(b)
        if pred is None:
            continue
        speech = None
        if b.has_speech and pred.has_speech:
            speech = (b.clip.start + b.facts.speech_start) - (
                pred.clip.start + pred.facts.speech_end)
        gaps.append(JoinGap(b.clip.recording_file, pred.clip.recording_file,
                            b.clip.start - pred.clip.end, speech))
    return gaps


def join_shares(gaps: Sequence[JoinGap], pauses: Sequence[float] = PAUSES,
                tolerance: float = JOIN_TOLERANCE) -> JoinShares:
    speech = tuple(g.speech_gap for g in gaps if g.speech_gap is not None)
    tightened = {p: sum(1 for s in speech if abs(s - p) <= tolerance) for p in pauses}
    butt = sum(1 for g in gaps if abs(g.file_gap) <= tolerance)
    return JoinShares(len(gaps), butt, tightened, speech)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of no values")
    pos = (len(ordered) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def deciles(values: Sequence[float]) -> list[float]:
    return [percentile(values, q) for q in DECILES]


def _histogram(values: Sequence[float]) -> tuple[tuple[float, int], ...]:
    """Counts of signed values in BIN-wide bins, empty bins included."""
    bins = [math.floor(v / BIN + 1e-9) for v in values]
    return tuple((k * BIN, bins.count(k)) for k in range(min(bins), max(bins) + 1))


def _group_labels(diffs: Mapping[str, float]) -> dict[str, int]:
    """Group sorted differences; a gap > GROUP_GAP starts a new group."""
    ordered = sorted(diffs, key=lambda n: (diffs[n], n))
    labels: dict[str, int] = {}
    group = 0
    for prev, name in zip([None, *ordered], ordered):
        if prev is not None and diffs[name] - diffs[prev] > GROUP_GAP:
            group += 1
        labels[name] = group
    return labels


def _group_fields(diffs: Mapping[str, float], a: Mapping[str, float]) -> dict:
    labels = _group_labels(diffs)
    count = max(labels.values()) + 1
    in_time = [labels[n] for n in sorted(diffs, key=lambda n: (a[n], n))]
    runs = 1 + sum(1 for x, y in zip(in_time, in_time[1:]) if x != y)
    members = [[diffs[n] for n in diffs if labels[n] == g] for g in range(count)]
    return dict(groups=count, group_runs=runs,
                group_sizes=tuple(len(m) for m in members),
                group_centres=tuple(statistics.median(m) for m in members))


def start_difference_stats(a: Mapping[str, float],
                           b: Mapping[str, float]) -> StartDiffStats:
    """Raw |b - a| and |(b - a) - median(b - a)| over common names, plus shape."""
    common = sorted(a.keys() & b.keys())
    diffs = {n: b[n] - a[n] for n in common}
    offset = statistics.median(diffs.values())
    resid = {n: abs(d - offset) for n, d in diffs.items()}
    values = list(resid.values())
    raw = [abs(d) for d in diffs.values()]
    top = sorted(common, key=lambda n: (-resid[n], n))[:TOP_OUTLIERS]
    return StartDiffStats(
        common=len(common), median_offset=offset,
        median=statistics.median(values), p90=percentile(values, 90),
        max=max(values),
        within={w: sum(1 for v in values if v <= w) for w in WITHIN},
        outliers=tuple((n, a[n], b[n], resid[n]) for n in top),
        raw_median=statistics.median(raw),
        raw_within={w: sum(1 for v in raw if v <= w) for w in WITHIN},
        histogram=_histogram(list(diffs.values())),
        **_group_fields(diffs, a),
    )


def _runs(ordered: Sequence[tuple[str, float, Optional[int]]],
          present: Collection[str]) -> tuple[Run, ...]:
    """Consecutive stretches of present / absent recordings."""
    runs: list[Run] = []
    group: list = []
    for item in ordered:
        if group and (group[-1][0] in present) != (item[0] in present):
            runs.append(_run(group, present))
            group = []
        group.append(item)
    if group:
        runs.append(_run(group, present))
    return tuple(runs)


def _run(group: Sequence[tuple[str, float, Optional[int]]],
         present: Collection[str]) -> Run:
    words = [w for _, _, w in group if w is not None]
    starts = [s for _, s, _ in group]
    return Run(group[0][0] in present, len(group), min(starts), max(starts),
               min(words, default=None), max(words, default=None))


def contents_of_test_file(final: Sequence[TimelineClip], test: Sequence[TimelineClip],
                       facts: Mapping[str, RecordingFacts]) -> TestContents:
    """Where TEST's recordings sit in FINAL, by FINAL time and by script word."""
    present = {c.recording_file for c in test}
    items = [(c.recording_file, c.start, facts[c.recording_file].first_word
              if c.recording_file in facts else None) for c in final]
    by_time = sorted(items, key=lambda i: (i[1], i[0]))
    by_script = sorted(items, key=lambda i: (i[2] is None, i[2] or 0, i[1], i[0]))
    final_at = {c.recording_file: (c.start, c.track) for c in final}
    same = sum(1 for c in test if c.recording_file in final_at
               and abs(final_at[c.recording_file][0] - c.start) <= SAME_START
               and final_at[c.recording_file][1] == c.track)
    in_final = present & set(final_at)
    return TestContents(len(in_final), len(final_at) - len(in_final), same,
                        _runs(by_time, present), _runs(by_script, present))


def guard_moves(warnings: Iterable[str]) -> tuple[GuardMove, ...]:
    """Speech-guard warnings of engine/chain_timeline.py, parsed."""
    moves: list[GuardMove] = []
    for text in warnings:
        m = GUARD_RE.match(text)
        if m is None:
            continue
        avoided = tuple(ca.bare_name(n) for n in m["others"].split(", "))
        moves.append(GuardMove(ca.bare_name(m["name"]), float(m["dist"]),
                               avoided, m["kind"] == TAKE_KIND))
    return tuple(moves)


def length_mismatches(clips: Sequence[ScoredClip],
                      facts: Mapping[str, RecordingFacts]) -> tuple[tuple[str, float, float], ...]:
    tol = RuleSettings().duration_tolerance
    return tuple((ca.bare_name(c.recording_file), c.end - c.start,
                  facts[c.recording_file].duration)
                 for c in clips if c.recording_file in facts
                 and abs((c.end - c.start) - facts[c.recording_file].duration) > tol)


def split_trims(found: Sequence[tuple[str, float, float]]) -> tuple[tuple, tuple]:
    """(clear trims: clip shorter by >= TRIM_LIMIT, the other mismatches)."""
    trims = tuple(m for m in found if m[2] - m[1] >= TRIM_LIMIT)
    return trims, tuple(m for m in found if m not in trims)


def stack_groups(pairs: Sequence[tuple]) -> int:
    """Connected groups of stacked takes (pairs inside a group share clips)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a.recording_file)] = find(b.recording_file)
    return len({find(x) for x in list(parent)})


def explain_join(gap: JoinGap, pauses: Sequence[float] = PAUSES,
                 tolerance: float = JOIN_TOLERANCE) -> str:
    """Category of a join further than `tolerance` from the predecessor's file end."""
    if abs(gap.file_gap) > FAR_GAP:
        return FAR_JOIN
    if abs(gap.file_gap) <= tolerance + NEAR_MARGIN:
        return NEAR_BUTT
    fits = [p for p in pauses
            if gap.speech_gap is not None and abs(gap.speech_gap - p) <= tolerance]
    if fits:
        return PAUSE_FIT + " " + ", ".join(f"{p:g}" for p in fits) + " s"
    return NEITHER

def order_break_pairs(clips: Sequence[ScoredClip],
                      facts: Mapping[str, RecordingFacts]) -> tuple[tuple[str, str], ...]:
    """The adjacent pairs timeline_rules counts as script order breaks."""
    seq = [p for p in _place(clips, facts)
           if p.facts.first_word is not None and p.facts.last_word is not None]
    return tuple((ca.bare_name(a.clip.recording_file), ca.bare_name(b.clip.recording_file))
                 for a, b in zip(seq, seq[1:]) if b.facts.last_word < a.facts.first_word)


def score_all(timelines: Mapping[str, Sequence[ScoredClip]],
              facts: Mapping[str, RecordingFacts],
              all_recordings: Collection[str],
              settings: RuleSettings = RuleSettings()) -> dict[str, RuleScores]:
    """One RuleScores per timeline, same facts and same recording list."""
    return {k: score_timeline(c, facts, all_recordings, settings)
            for k, c in timelines.items()}


# ================================================================== rendering

RULE_ROWS = (
    ("placed or listed", lambda s: str(s.placed_or_listed)),
    ("unaccounted", lambda s: str(s.unaccounted)),
    ("script order breaks", lambda s: str(s.script_order_breaks)),
    ("takes aligned", lambda s: f"{s.takes_aligned} / {s.takes_total}"),
    ("joins on time", lambda s: f"{s.joins_on_time} / {s.joins_total}"),
    ("whole files", lambda s: "yes" if s.whole_files else "no"),
    ("unrelated speech overlaps", lambda s: str(s.unrelated_speech_overlaps)),
)


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render_rule_table(scores: Mapping[str, RuleScores]) -> str:
    keys = list(scores)
    rows = [[label] + [fmt(scores[k]) for k in keys] for label, fmt in RULE_ROWS]
    return _table(["Rule", *keys], rows)


def _pct(part: int, whole: int) -> str:
    return f"{part} / {whole} ({100.0 * part / whole:.0f}%)" if whole else "0 / 0"


def _s(value: float) -> str:
    return f"{value:.3f} s"


# ================================================================== loading


def facts_from_input(item: ChainInput) -> RecordingFacts:
    """The facts the runner uses: usable anchors, region words, speech, duration."""
    ev = item.evidence
    return RecordingFacts(ev.first_word, ev.last_word, _usable_times(item),
                          item.speech_start, item.speech_end, item.duration)


def _plan_clips(outputs: rct.ChainOutputs) -> tuple[TimelineClip, ...]:
    unknown = {c.recording_file for c in outputs.result.unknown_clips}
    return tuple(
        TimelineClip(c.recording_file, c.timeline_start, c.timeline_end,
                     t.track_index, c.recording_file in unknown)
        for t in outputs.plan.tracks for c in t.clips)


def load_pipeline() -> Pipeline:
    """The runner's own data and output, default options; nothing is written."""
    options = rct.parse_args([])
    data, _ = rct.resolve_durations(options, rct.load_data())
    outputs = rct.build_outputs(options, data)
    names = [r.recording_file for r in data.recordings]
    ranks = ca.order_ranks(names, data.creation_times)
    inputs = ca.build_chain_inputs(data.recordings, outputs.evidence, data.anchors, ranks)
    unknowns = tuple((ca.bare_name(e.recording_file), e.reason, e.candidates)
                     for e in outputs.result.unknown_entries)
    return Pipeline({i.evidence.recording_file: facts_from_input(i) for i in inputs},
                    ranks, _plan_clips(outputs), outputs.result.warnings, unknowns)


def _editor(path: Path, names: Iterable[str]) -> MappedClips:
    return map_editor_clips(read_drt_clips(path, fps=DRT_FPS), names)


def _starts(clips: Iterable[TimelineClip]) -> dict[str, float]:
    return {c.recording_file: c.start for c in clips}


def _track_range(clips: Iterable[TimelineClip]) -> tuple[int, int]:
    tracks = [c.track for c in clips if not c.is_unknown]
    return min(tracks), max(tracks)


def _off_time(gaps: Sequence[JoinGap]) -> tuple[JoinGap, ...]:
    return tuple(g for g in gaps if abs(g.file_gap) > JOIN_TOLERANCE)


def evaluate(test_path: Path, final_path: Path) -> Evaluation:
    """Everything the document needs; reads only, writes nothing."""
    pipe = load_pipeline()
    names = sorted(pipe.facts)
    test, final = _editor(test_path, names), _editor(final_path, names)
    clips = {"TEST": test.clips, "FINAL": final.clips, "new": pipe.clips}
    scored = {k: to_scored(v) for k, v in clips.items()}
    pause_scores = {
        k: {p: score_timeline(scored[k], pipe.facts, names, RuleSettings(tighten_pause=p))
            for p in PAUSES} for k in ("FINAL", "new")}
    gaps = {k: join_gaps(scored[k], pipe.facts) for k in ("FINAL", "new")}
    pairs = {k: stacked_pairs(v, pipe.facts) for k, v in clips.items()}
    return Evaluation(
        total_recordings=len(names),
        clip_counts={k: len(v) for k, v in clips.items()},
        track_counts={k: len({c.track for c in v if not c.is_unknown})
                      for k, v in clips.items()},
        ends={k: max(c.end for c in v) for k, v in clips.items()},
        scores=score_all(scored, pipe.facts, names),
        pause_scores=pause_scores,
        length_mismatches={k: length_mismatches(v, pipe.facts) for k, v in scored.items()},
        order_breaks={k: order_break_pairs(v, pipe.facts) for k, v in scored.items()},
        unmatched={"TEST": test.unmatched, "FINAL": final.unmatched},
        structure=start_difference_stats(_starts(final.clips), _starts(pipe.clips)),
        track_order={k: track_order_stats(v, pipe.ranks) for k, v in pairs.items()},
        joins={k: join_shares(v) for k, v in gaps.items()},
        off_joins={k: _off_time(v) for k, v in gaps.items()},
        test_contents=contents_of_test_file(final.clips, test.clips, pipe.facts),
        guard_moves=guard_moves(pipe.warnings),
        unknowns=pipe.unknowns,
        track_ranges={k: _track_range(v) for k, v in clips.items()},
        stack_group_counts={k: stack_groups(v) for k, v in pairs.items()},
        test_in_final=len(_starts(test.clips).keys() & _starts(final.clips).keys()),
    )


# ================================================================== document

TITLE = "# Evaluation against the editor's timelines"
RULE_READINGS = (
    ("placed or listed", "How many of the {n} recordings appear on the timeline "
     "at all (as a placed clip or on the unknown track)."),
    ("unaccounted", "How many of the {n} recordings are missing from the timeline. "
     "For TEST this is expected: the editor removed {test_missing} recordings from "
     "that file (D7), so here it is not an error of the editor."),
    ("script order breaks", "Neighbouring placed clips (ordered by when their speech "
     "starts) where the later clip's last script word comes before the earlier "
     "clip's first script word."),
    ("takes aligned", "Pairs of placed clips that share at least one usable script "
     "word, and how many of them say their first shared word within 0.5 s of each "
     "other (D28)."),
    ("joins on time", "Clips that share no word with any clip before them and have a "
     "script-earlier predecessor, and how many start within 0.5 s of that "
     "predecessor's file end (butt-join, D12)."),
    ("whole files", "Every clip is as long as its audio file, within 0.05 s (D1)."),
    ("unrelated speech overlaps", "Pairs of clips that share no script word whose "
     "spoken parts overlap by more than 0.05 s (D28)."),
)


def _absent_runs(c: TestContents) -> list[Run]:
    return [r for r in c.runs_by_time if not r.present]


def _run_text(r: Run) -> str:
    words = (f"first script words {r.word_lo}-{r.word_hi}" if r.word_lo is not None
             else "no script words")
    return f"FINAL starts {r.start_lo:.1f}-{r.start_hi:.1f} s, {words}"


def _test_bullet(c: TestContents) -> str:
    absent = _absent_runs(c)
    head = f"- TEST holds {c.present} of FINAL's {c.present + c.absent} recordings; "
    if len(absent) == 1:
        return head + f"the {c.absent} it lacks are one consecutive block ({_run_text(absent[0])})."
    return head + f"the {c.absent} it lacks form {len(absent)} separate stretches (see below)."


def _summary(e: Evaluation) -> list[str]:
    f, n = e.scores["FINAL"], e.scores["new"]
    to_f, to_n = e.track_order["FINAL"], e.track_order["new"]
    jf = e.joins["FINAL"]
    return [
        "## Summary", "",
        "- The new output was built to follow these five rules, so its higher scores "
        "are expected by construction and do not show that it is better than the "
        "editor's timelines; the editor's counts are a reference for how one "
        "person's hand edit relates to the rules.",
        f"- Rule scores, new output vs editor FINAL: order breaks {n.script_order_breaks} "
        f"vs {f.script_order_breaks}; takes aligned {n.takes_aligned}/{n.takes_total} vs "
        f"{f.takes_aligned}/{f.takes_total}; joins on time {n.joins_on_time}/{n.joins_total} "
        f"vs {f.joins_on_time}/{f.joins_total}; unrelated speech overlaps "
        f"{n.unrelated_speech_overlaps} vs {f.unrelated_speech_overlaps}; unaccounted "
        f"{n.unaccounted} vs {f.unaccounted}.",
        f"- Track order of stacked takes in FINAL ({to_f.pairs} pairs): the lower track "
        f"goes to the earlier start (ties by recording rank) in "
        f"{_pct(to_f.start_rule, to_f.pairs)}, to the earlier recording in "
        f"{_pct(to_f.lower_rank, to_f.pairs)}. New output: "
        f"{_pct(to_n.start_rule, to_n.pairs)} and {_pct(to_n.lower_rank, to_n.pairs)}.",
        f"- Joins in FINAL: {_pct(jf.butt, jf.total)} start within 0.5 s of the "
        f"predecessor's file end (butt-join); median speech-to-speech gap "
        f"{_s(statistics.median(jf.speech_gaps))}.",
        _test_bullet(e.test_contents),
        f"- Informational only: timeline end {e.ends['FINAL']:.1f} s (FINAL) vs "
        f"{e.ends['new']:.1f} s (new); after removing one median offset the start "
        f"difference is median {_s(e.structure.median)}, at most {_s(e.structure.max)}.",
        "",
    ]


def _unmatched_text(e: Evaluation) -> str:
    names = e.unmatched["TEST"] + e.unmatched["FINAL"]
    listed = f" ({', '.join(names)})" if names else ""
    return (f"Unmatched editor clips: TEST {len(e.unmatched['TEST'])}, "
            f"FINAL {len(e.unmatched['FINAL'])}{listed}.")


def _method(e: Evaluation) -> list[str]:
    return [
        "## Method", "",
        "Three timelines are scored with `engine/timeline_rules.score_timeline` under "
        "one shared set of facts per recording, built from the pipeline's data exactly "
        "as `run_chain_timeline.py` sees it (usable anchors, evidence region first and "
        "last script word, spoken interval, file duration):", "",
        f"1. the editor's TEST timeline ({e.clip_counts['TEST']} clips, "
        f"{e.track_counts['TEST']} tracks),",
        f"2. the editor's FINAL timeline ({e.clip_counts['FINAL']} clips, "
        f"{e.track_counts['FINAL']} tracks),",
        f"3. the new chain output with default options (fps 24, no tightening): "
        f"{e.clip_counts['new']} clips on {e.track_counts['new']} tracks plus the "
        f"unknown track.", "",
        "Editor clips are matched to recordings by bare file name. " + _unmatched_text(e),
        "All rule settings are the defaults (`RuleSettings()`: 0.5 s for takes and "
        "joins, 0.05 s for speech overlap and file length, `tighten_pause=None`). "
        f"`all_recordings` is the list of all {e.total_recordings} recordings for every "
        "timeline.", "",
        "The new output was built to follow exactly these rules (script order, "
        "first-shared-word alignment of takes, butt-joins, the speech guard, whole "
        "files), so its higher scores are expected by construction and are not "
        "evidence that it is better than the editor's timelines. The editor's counts "
        "are a reference for how one person's hand edit relates to the rules.", "",
        "Positions in the editor's files are **not a target** (D9, D10, D27). The "
        "editor's timeline is one subjective result of one person; the comparison "
        "is on rules (order, stacking, joining, whole files), never on start times. "
        "No number in this document is a pass/fail threshold.", "",
    ]


def _rule_details(e: Evaluation) -> list[str]:
    lines = []
    for key in TIMELINES:
        breaks = ", ".join(f"{a} then {b}" for a, b in e.order_breaks[key]) or "none"
        lengths = ", ".join(f"{n} (clip {c:.3f} s, file {d:.3f} s)"
                            for n, c, d in e.length_mismatches[key]) or "none"
        lines.append(f"- {key}: order breaks: {breaks}. Clips not as long as their "
                     f"file (more than 0.05 s): {lengths}.")
    return lines


def _frames(seconds: float) -> str:
    return f"{seconds:.3f} s, about {seconds / FRAME:.1f} frames"


def _whole_files(e: Evaluation) -> list[str]:
    """Clips shorter than their file: clear trims apart from frame-sized gaps."""
    lines = ["Whole files, split by size:", ""]
    for key in TIMELINES:
        trims, small = split_trims(e.length_mismatches[key])
        trim_text = ", ".join(f"{n} (short by {_frames(d - c)})"
                              for n, c, d in trims) or "none"
        small_text = ", ".join(f"{n} (short by {_frames(d - c)})"
                               for n, c, d in small) or "none"
        lines.append(f"- {key}: clear trims (shorter by {TRIM_LIMIT:g} s or more): "
                     f"{trim_text}. Shorter by less: {small_text}.")
    lines += ["", "A difference of a few frames may be frame rounding or codec priming, "
              "not an editorial cut (the project rule is never to cut audio); only the "
              "clear trims look like a deliberate shortening.", ""]
    return lines


def _rules_section(e: Evaluation) -> list[str]:
    missing = e.scores["TEST"].unaccounted
    lines = ["## Rule scores (D11)", "", render_rule_table(e.scores), "",
             "What each row means:", ""]
    lines += [f"- **{label}**: " + text.format(n=e.total_recordings, test_missing=missing)
              for label, text in RULE_READINGS]
    lines += ["", "Details behind the counts:", "", *_rule_details(e), "",
              "`takes total` counts clip pairs sharing a usable word, so it depends "
              "only on which recordings are on the timeline: "
              f"FINAL has {e.clip_counts['FINAL']} clips, new {e.clip_counts['new']}, "
              f"TEST {e.clip_counts['TEST']} (of {e.total_recordings} recordings).", "",
              *_whole_files(e)]
    return lines


def _structure_section(e: Evaluation) -> list[str]:
    s = e.structure
    rows = [(ca.bare_name(n), f"{a:.3f}", f"{b:.3f}", f"{r:.3f}")
            for n, a, b, r in s.outliers]
    within = ", ".join(f"{s.within[w]} within {w:g} s" for w in WITHIN)
    return [
        "## Informational structure comparison (not a target)", "",
        "The editor's FINAL file is one subjective result. These numbers describe "
        "how similar the shapes are; they are not errors.", "",
        f"- Recordings in both FINAL and the new output: {s.common}.",
        f"- Timeline end: FINAL {e.ends['FINAL']:.3f} s, new {e.ends['new']:.3f} s.",
        f"- Start difference (new minus FINAL), raw: median {_s(s.raw_median)}; "
        + ", ".join(f"{s.raw_within[w]} within {w:g} s" for w in WITHIN)
        + f" (of {s.common}).",
        f"- Start difference (new minus FINAL), after removing the median offset "
        f"({s.median_offset:+.3f} s): median {_s(s.median)}, p90 {_s(s.p90)}, "
        f"max {_s(s.max)}; {within} (of {s.common}).",
        "", "Largest differences after removing the offset:", "",
        _table(["Recording", "FINAL start (s)", "new start (s)",
                "abs(difference - offset) (s)"], rows),
        "", _outlier_reading(s), "", _groups_reading(s), "",
    ]


def _groups_reading(s: StartDiffStats) -> str:
    sizes = ", ".join(str(n) for n in s.group_sizes)
    centres = ", ".join(f"{c:+.2f}" for c in s.group_centres)
    shape = ("The distribution looks two-grouped" if s.groups == 2
             else f"The signed differences fall into {s.groups} group(s)")
    return (f"{shape}: sorted signed differences split wherever neighbours are more "
            f"than {GROUP_GAP:g} s apart, giving groups of {sizes} recordings with "
            f"median differences {centres} s; along the timeline the groups come in "
            f"{s.group_runs} run(s). One offset cannot describe both groups.")


def _outlier_reading(s: StartDiffStats) -> str:
    values = [r for *_, r in s.outliers]
    spread = max(values) - min(values)
    return (f"The {len(values)} largest differences lie within {spread:.3f} s of each "
            f"other ({min(values):.3f}-{max(values):.3f} s). A single offset cannot "
            "remove a difference that changes along the timeline, so these numbers mix "
            "local disagreements with differences that build up over a stretch; they "
            "do not say which timeline is better.")


def _track_rows(e: Evaluation) -> list[list[str]]:
    rows = []
    for key in ("FINAL", "TEST", "new"):
        t = e.track_order[key]
        rows.append([key, str(t.pairs), _pct(t.lower_rank, t.pairs),
                     _pct(t.earlier_start, t.pairs), _pct(t.both, t.pairs),
                     str(t.start_ties), _pct(t.start_rule, t.pairs)])
    return rows


def _track_verdict(t: TrackOrderStats) -> str:
    counts = f"{t.start_rule} vs {t.lower_rank} of {t.pairs} pairs"
    if t.start_rule > t.lower_rank:
        return f"agrees with more of the editor's pairs ({counts})"
    if t.start_rule < t.lower_rank:
        return f"agrees with fewer of the editor's pairs ({counts})"
    return f"agrees with as many of the editor's pairs ({counts})"


def _range_text(e: Evaluation) -> str:
    return ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in e.track_ranges.items()
                     if k != "new")


def _lean_text(f: TrackOrderStats) -> str:
    if f.lower_rank > f.start_rule:
        return (f"The editor's FINAL file leans the other way: recording rank agrees "
                f"with {f.lower_rank} of {f.pairs} pairs, start first with {f.start_rule}.")
    if f.lower_rank < f.start_rule:
        return (f"The editor's FINAL file agrees more with the current rule: start "
                f"first with {f.start_rule} of {f.pairs} pairs, recording rank with "
                f"{f.lower_rank}.")
    return f"In the editor's FINAL file both rules agree with {f.start_rule} of {f.pairs} pairs."


def _track_section(e: Evaluation) -> list[str]:
    f, n = e.track_order["FINAL"], e.track_order["new"]
    header = ["Timeline", "stacked pairs", "lower track = lower recording rank",
              "lower track = earlier start", "both", "exact start ties",
              "start first, rank for ties"]
    return [
        "## Track order of stacked takes (D15)", "",
        "A stacked pair is two placed clips whose script ranges overlap AND whose "
        "timeline spans overlap (the same definition as the likely-best-take groups "
        "in `engine/chain_report.py`). For each pair on different tracks the table "
        "says which take got the lower track. Recording rank is the runner's "
        "creation-time rank (`order_ranks`). Track numbers in the editor files are "
        f"raw ({_range_text(e)}) and in the new output they are the plan's track "
        "index; only the order within a pair is compared.", "",
        _table(header, _track_rows(e)), "",
        f"Answer, from the measured fractions only: on the editor's FINAL file, the "
        f"new output's rule (start time first, recording rank only for exact ties) "
        f"{_track_verdict(f)} than a rule 'recording rank first among overlapping "
        f"takes' would. TEST: {_track_verdict(e.track_order['TEST'])}. Neither "
        f"rule describes every editor pair.", "",
        f"The new output itself follows 'start first' in {_pct(n.start_rule, n.pairs)} "
        "of its pairs, not all: its tracks are filled lowest-free-track first, so a "
        "take that starts later can get a lower track that an earlier clip has "
        "already left (pairwise order is a consequence, not the rule itself).", "",
        f"Not independent evidence: {e.test_contents.same_start_and_track} of TEST's "
        f"{e.clip_counts['TEST']} clips have the same start and track as in FINAL, so "
        "TEST largely repeats FINAL. The pairs also come in stack groups: the "
        f"{f.pairs} FINAL pairs form {e.stack_group_counts['FINAL']} groups of "
        "connected takes, so they are not independent observations either.", "",
        "**Question for you:** D15 says 'track order follows recording order'. The "
        "implementation uses start time first and recording order only for takes "
        "that start at exactly the same time. Should stacked takes instead be ordered "
        "by recording order first (lower track = recorded earlier), even when the "
        f"earlier recording starts later on the timeline? {_lean_text(f)} "
        "It is one person's result.", "",
    ]


def _decile_rows(e: Evaluation) -> list[list[str]]:
    return [[k, str(len(e.joins[k].speech_gaps))]
            + [f"{v:.2f}" for v in deciles(e.joins[k].speech_gaps)]
            for k in ("FINAL", "new")]


def _share_rows(e: Evaluation) -> list[list[str]]:
    rows = []
    for k in ("FINAL", "new"):
        j = e.joins[k]
        rows.append([k, "butt-join (file end)", _pct(j.butt, j.total), "-"])
        for p in PAUSES:
            either = e.pause_scores[k][p].joins_on_time
            rows.append([k, f"tightened, pause {p:g} s", _pct(j.tightened[p], j.total),
                         _pct(either, j.total)])
    return rows


def _off_joins(e: Evaluation, key: str) -> str:
    return ", ".join(f"{ca.bare_name(g.recording_file)} after "
                     f"{ca.bare_name(g.predecessor)} ({g.file_gap:+.2f} s"
                     + (", far from any join" if abs(g.file_gap) > FAR_GAP else "") + ")"
                     for g in e.off_joins[key]) or "none"


def _explained(e: Evaluation) -> list[tuple[JoinGap, str]]:
    return [(g, explain_join(g)) for g in e.off_joins["FINAL"]]


def _explain_rows(items: Sequence[tuple[JoinGap, str]]) -> list[list[str]]:
    return [[ca.bare_name(g.recording_file), f"{g.file_gap:+.2f}",
             "-" if g.speech_gap is None else f"{g.speech_gap:.2f}", cat]
            for g, cat in items]


def _joins_reading(e: Evaluation) -> str:
    j, s = e.joins["FINAL"], e.scores["FINAL"]
    d = deciles(j.speech_gaps)
    best_small = max(j.tightened[p] for p in PAUSES if p <= 1.0)
    either3 = e.pause_scores["FINAL"][max(PAUSES)].joins_on_time
    items = _explained(e)
    near = sum(1 for _, c in items if c == NEAR_BUTT)
    far = sum(1 for _, c in items if c == FAR_JOIN)
    pause = sum(1 for _, c in items if c.startswith(PAUSE_FIT))
    neither = [ca.bare_name(g.recording_file) for g, c in items if c == NEITHER]
    tail = f" ({', '.join(neither)}; R4, still open)." if neither else "."
    return (
        f"Reading: in FINAL, {_pct(j.butt, j.total)} of the joins start within "
        f"0.5 s of the predecessor's file end, so butt-joining agrees with most of them "
        f"(rule score {s.joins_on_time} / {s.joins_total}). The speech-to-speech gap on "
        f"joins runs from {d[0]:.2f} s (p10) to {d[-1]:.2f} s (p90), median "
        f"{statistics.median(j.speech_gaps):.2f} s. For a butt-join this gap is just "
        f"the two files' own silent edges; whether the editor meant a pause is not known. "
        f"A fixed pause of 1 s or less fits at most {best_small} join(s). A 2-3 s pause "
        f"fits more, but mostly joins butt-join already agrees with: butt-join or a 3 s "
        f"pause together agree with {either3} / {j.total}, {either3 - j.butt} more than "
        f"butt-join alone. Of the {len(items)} FINAL joins further than 0.5 s from the "
        f"file end, {near} miss the butt-join tolerance by {NEAR_MARGIN:g} s or less, "
        f"{pause} fit a pause from the tested list (each join is counted once, in the "
        f"first category that applies), {far} is/are far from any "
        f"join (a recording placed elsewhere, e.g. parked at the end) and "
        f"{len(neither)} fit neither rule" + tail
    )


def _joins_section(e: Evaluation) -> list[str]:
    return [
        "## Joins (R4)", "",
        "A join is what `timeline_rules` counts: a clip that shares no usable word "
        "with any clip placed before it (by speech start) and has a script-earlier "
        "predecessor. This is narrower than gap-analysis section 8 (quoted from earlier "
        "analysis, not recomputed by this tool: 132 recordings with any script-earlier "
        "clip): clips that partly re-read earlier lines count as takes here, not as "
        "joins.", "",
        "Speech-to-speech gap on joins (s), deciles:", "",
        _table(["Timeline", "joins with speech", *[f"p{q}" for q in DECILES]],
               _decile_rows(e)), "",
        "Share of joins within +-0.5 s of each rule (the last column is the rule "
        "score with `tighten_pause` set: butt-join OR the tightened pause):", "",
        _table(["Timeline", "rule", "within 0.5 s", "butt or tightened (score)"],
               _share_rows(e)), "",
        f"FINAL joins more than 0.5 s from the file end: {_off_joins(e, 'FINAL')}.", "",
        f"New-output joins more than 0.5 s from the file end: {_off_joins(e, 'new')}.", "",
        "Each FINAL join further than 0.5 s from the file end, with the category it "
        "falls in (offset = start minus predecessor's file end; speech gap = "
        "speech-to-speech gap):", "",
        _table(["Recording", "offset from file end (s)", "speech gap (s)", "category"],
               _explain_rows(_explained(e))), "",
        _joins_reading(e), "",
    ]


def _runs_table(runs: Sequence[Run]) -> str:
    rows = [["in TEST" if r.present else "not in TEST", str(r.count),
             f"{r.start_lo:.1f}-{r.start_hi:.1f}",
             f"{r.word_lo}-{r.word_hi}" if r.word_lo is not None else "-"]
            for r in runs]
    return _table(["Stretch", "recordings", "FINAL start range (s)",
                   "first script word range"], rows)


def _contents_reading(c: TestContents) -> str:
    absent = _absent_runs(c)
    runs = c.runs_by_time
    if len(absent) == 1 and runs[0].present and runs[-1].present:
        return ("Reading: the recordings missing from TEST are one consecutive block "
                f"in the middle of FINAL ({_run_text(absent[0])}), with recordings "
                "kept before and after it, in time order and in script order. The "
                "numbers support 'removed from the middle', not 'removed near the end'.")
    return (f"Reading: the missing recordings form {len(absent)} stretch(es) "
            "(table above); see the ranges for where they sit.")


def _contents_section(e: Evaluation) -> list[str]:
    c = e.test_contents
    same_order = c.runs_by_time == c.runs_by_script
    return [
        "## What the TEST file contains (R6, A3 follow-up)", "",
        f"TEST has {c.present} recordings, "
        + ("all of them" if e.test_in_final == c.present else f"{e.test_in_final} of them")
        + f" in FINAL; {c.absent} of "
        f"FINAL's recordings are not in TEST. {c.same_start_and_track} of TEST's "
        f"clips have the same start and track as in FINAL. TEST ends at "
        f"{e.ends['TEST']:.1f} s.", "",
        "FINAL's recordings in FINAL time order, grouped into stretches that are / "
        "are not in TEST:", "",
        _runs_table(c.runs_by_time), "",
        ("Grouped in script order (first script word) instead, the stretches are "
         "identical." if same_order else "Grouped in script order instead:"),
        "" if same_order else "\n" + _runs_table(c.runs_by_script) + "\n",
        _contents_reading(c), "",
    ]


def _guard_section(e: Evaluation) -> list[str]:
    rows = [[m.recording, f"{m.distance:.3f}", ", ".join(m.avoided),
             "take (shared-word alignment given up)" if m.was_take else "join"]
            for m in e.guard_moves]
    unknown = [[n, r, ", ".join(f"{c.first_word}-{c.last_word} ({c.score:g})"
                                for c in cands) or "none"]
               for n, r, cands in e.unknowns]
    return [
        "## Speech-guard moves and unknown recordings", "",
        f"The speech guard (D28) moved {len(e.guard_moves)} recording(s) later so "
        "their speech does not overlap unrelated speech (from the runner's warnings):", "",
        _table(["Recording", "moved later by (s)", "speech avoided", "kind"], rows), "",
        f"Unknown recordings (placed at the end, D16): {len(e.unknowns)}.", "",
        _table(["Recording", "reason", "tied candidates"], unknown), "",
    ]


KNOWN_LIMITS = [
    "## Known limits and unverified items", "",
    "- **Resolve marker display is unverified.** With `--markers`, break markers (D13) "
    "are written into the OTIO/xmeml export, but nobody has checked how DaVinci "
    "Resolve shows them. This evaluation runs without markers; they do not affect "
    "any number here.",
    "- **Recording order comes from file creation times.** Copying `RECORDINGS/` can "
    "reset them; that changes recording ranks, the reference take and so take "
    "positions (see `utils/chain_assembly.py`). The track-order fractions above use "
    "the creation times on this machine today.",
    "- **Candidate spans are approximated** from each candidate's own evidence "
    "(`candidate_span`). Quoted from earlier analysis (not recomputed by this tool): "
    "`262` is unknown with no tied candidates listed: its best "
    "candidate score is unique; the tie noted in Q5c is between "
    "`alternative_alignments` values. The proposal to use those values as the "
    "candidate score is deferred (not applied).",
    "- **ffprobe fallback.** When ffprobe fails, the loader uses the last word end as "
    "the duration; the runner re-probes and fails unless "
    "`--allow-fallback-durations` is given. The facts here use the same corrected "
    "durations, so the 'whole files' rule is only as good as those durations.",
    "- **`230(1)` is placed by D17** (quoted from earlier analysis, not recomputed by "
    "this tool): 'One final chip.' matches master sentence "
    "915-917 exactly, so the whole-sentence rule places it there, although Q5c "
    "expected it to be tied (that tie was between verification similarities). "
    "Needs your confirmation.",
    "- **Editor clip lengths are frame-rounded** (1/24 s); the whole-file tolerance "
    "(0.05 s) is just above one frame.",
    "- **Not verified:** that the editor intended any of the patterns measured here; "
    "they are observed counts on two files by one person. The pairwise track-order "
    "measure does not model how the editor actually picks tracks.",
    "",
]


def rerun_section(args: Sequence[str]) -> list[str]:
    """The re-run command, built from the arguments actually used."""
    return [
        "## How to re-run", "",
        "From the repository root:", "",
        "```",
        ".venv/Scripts/python.exe tools/evaluate_against_editor.py " + " ".join(args),
        "```", "",
        "Every number above is produced by this command; the tool reads the two .drt "
        "files (through `utils/drt_reader.py`), `Data/*.pkl`, `Meta/Raw_Results` and "
        "`RECORDINGS/`, and writes only the `--out` file.", "",
    ]


def rerun_args(
    test: Path, final: Path, out: Optional[Path], placeholders: bool = False
) -> list[str]:
    """The arguments shown in the re-run command (placeholders hide local paths)."""
    args = ["--test", TEST_PLACEHOLDER if placeholders else test.as_posix(),
            "--final", FINAL_PLACEHOLDER if placeholders else final.as_posix()]
    if out is not None:
        args += ["--out", out.as_posix()]
    return args


def render_document(e: Evaluation, rerun_args: Optional[Sequence[str]] = None) -> str:
    args = rerun_args if rerun_args is not None else [
        "--test", TEST_PLACEHOLDER, "--final", FINAL_PLACEHOLDER]
    parts = [[TITLE, "", "Generated by `tools/evaluate_against_editor.py`.", ""],
             _summary(e), _method(e), _rules_section(e), _structure_section(e),
             _track_section(e), _joins_section(e), _contents_section(e),
             _guard_section(e), KNOWN_LIMITS, rerun_section(args)]
    return "\n".join(line for part in parts for line in part).rstrip() + "\n"


# ================================================================== CLI


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score TEST, FINAL and the new output on D11.")
    p.add_argument("--test", type=Path, required=True,
                   help="the editor's TEST .drt file")
    p.add_argument("--final", type=Path, required=True,
                   help="the editor's FINAL .drt file")
    p.add_argument("--out", type=Path, default=None,
                   help="markdown file to write (printed when omitted)")
    p.add_argument("--placeholder-paths", action="store_true",
                   help="show <path to ...> placeholders in the re-run command")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        used = rerun_args(args.test, args.final, args.out, args.placeholder_paths)
        text = render_document(evaluate(args.test, args.final), used)
    except (OSError, ValueError) as exc:
        print(f"EVALUATION FAILED\n{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.out is None:
        print(text)
    else:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
