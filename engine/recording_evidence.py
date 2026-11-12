"""Placement evidence for one recording (gap B, D17-D20).

Pure module: plain data in, plain data out.  This step implements the
region rule (D20), fragment/tie handling (D17-D19) and the decisions file
override (D25): a ``Decision`` replaces the automatic result entirely.

Fragments (D17-D19): a recording with 1..``short_fragment_words`` unique
matched words skips the region logic and is placed from its candidates.  A
candidate equal to a whole master sentence (``sentence_ranges``) is preferred;
otherwise any candidate is accepted.  Several equally good candidates make the
recording ``unknown`` with the tied candidates listed.  A fragment with no
candidate data falls back to the region logic.

A placed result can have ``anchored_words == ()`` when the chosen span holds
none of the recording's matched words (a fragment's best partial candidate,
or a person's position decision).  engine/chain_timeline.py handles both: an
automatic one becomes an unknown recording with its span reported, and a
decision (``from_decision`` True) is joined by its script position.

Region rule: a region is a chain of segments (audio order) whose matched
script words increase: each segment's lowest matched word is >= the previous
chain segment's highest matched word.  Segments are not required to be
adjacent, so a stray segment in the middle of a recording does not split the
main region in two.  The chain with the most matched words (ties: highest
word-weighted confidence) decides placement if its share of all matched
words reaches ``min_dominance``.  Every other segment that has matches is
ignored for placement and listed in ``ignored_segments``.  Segments without
matched words belong to no region and are not reported as ignored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from utils.models import KIND_UNKNOWN, Decision

STATUS_PLACED = "placed"
STATUS_UNKNOWN = "unknown"

# Chosen from the 134 recordings in Data/segment_alignments.pkl: 128 have a
# best-chain share of 1.0 and the other six (one stray segment each) lie
# between 0.82 and 0.984.  Two equal regions give 0.5.  0.6 is a clear
# majority that sits well below every real recording and above a tie.
DEFAULT_MIN_DOMINANCE = 0.6
DEFAULT_SHORT_FRAGMENT_WORDS = 4
# Scores closer than this are the same score (float noise must not split a tie).
SCORE_TIE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class CandidateSpan:
    first_word: int
    last_word: int
    score: float


@dataclass(frozen=True)
class SegmentEvidence:
    segment_id: int
    matched_words: tuple[int, ...]
    confidence: float
    candidates: tuple[CandidateSpan, ...]


@dataclass(frozen=True)
class EvidenceSettings:
    min_dominance: float = DEFAULT_MIN_DOMINANCE
    short_fragment_words: int = DEFAULT_SHORT_FRAGMENT_WORDS


@dataclass(frozen=True)
class RecordingEvidence:
    recording_file: str
    status: str
    first_word: Optional[int]
    last_word: Optional[int]
    anchored_words: tuple[int, ...]
    ignored_segments: tuple[int, ...]
    candidates: tuple[CandidateSpan, ...]
    reason: str
    # True only for a person's "position" decision (D25): the chain may then
    # place it by script position even when no matched word lies in its span.
    from_decision: bool = False


Region = tuple[SegmentEvidence, ...]


def _best_region(segments: Sequence[SegmentEvidence]) -> Region:
    """Heaviest chain of segments whose matched words increase in script order.

    Score per chain is (matched words, word-weighted confidence), where the
    second term is sum(confidence * len(matched_words)); for equal word counts
    it orders chains exactly like the word-weighted mean confidence.  Both
    terms are additive, so an O(n^2) DP with back-pointers is optimal.
    """
    # Accepted D20 behaviour: a stray that increases in script order relative
    # to the main region joins the chain, wherever it is in audio order.
    matched = [s for s in segments if s.matched_words]
    lows = [min(s.matched_words) for s in matched]
    highs = [max(s.matched_words) for s in matched]
    scores: list[tuple[int, float]] = []
    previous: list[Optional[int]] = []
    for i, segment in enumerate(matched):
        words = len(segment.matched_words)
        own = (words, segment.confidence * words)
        best_j: Optional[int] = None
        for j in range(i):
            if highs[j] <= lows[i] and (best_j is None or scores[j] > scores[best_j]):
                best_j = j
        base = scores[best_j] if best_j is not None else (0, 0.0)
        scores.append((base[0] + own[0], base[1] + own[1]))
        previous.append(best_j)
    if not matched:
        return ()
    end: Optional[int] = max(range(len(matched)), key=lambda i: scores[i])
    chain: list[SegmentEvidence] = []
    while end is not None:
        chain.append(matched[end])
        end = previous[end]
    return tuple(reversed(chain))


def _unknown(recording_file: str, reason: str) -> RecordingEvidence:
    return RecordingEvidence(
        recording_file=recording_file,
        status=STATUS_UNKNOWN,
        first_word=None,
        last_word=None,
        anchored_words=(),
        ignored_segments=(),
        candidates=(),
        reason=reason,
    )


def _merge_candidates(
    segments: Sequence[SegmentEvidence],
) -> tuple[CandidateSpan, ...]:
    """Union of all candidates; a duplicate span keeps its highest score."""
    best: dict[tuple[int, int], float] = {}
    for segment in segments:
        for c in segment.candidates:
            key = (c.first_word, c.last_word)
            best[key] = max(c.score, best.get(key, c.score))
    return tuple(CandidateSpan(f, l, sc) for (f, l), sc in sorted(best.items()))


def _top_scoring(pool: Sequence[CandidateSpan]) -> tuple[CandidateSpan, ...]:
    top = max(c.score for c in pool)
    return tuple(c for c in pool if top - c.score <= SCORE_TIE_TOLERANCE)


def _fragment_evidence(
    recording_file: str,
    segments: Sequence[SegmentEvidence],
    sentence_ranges: Sequence[tuple[int, int]],
    candidates: Sequence[CandidateSpan],
) -> RecordingEvidence:
    whole = set(sentence_ranges)
    whole_candidates = [c for c in candidates if (c.first_word, c.last_word) in whole]
    is_whole = bool(whole_candidates)
    top = _top_scoring(whole_candidates if is_whole else candidates)
    kind = "whole-sentence" if is_whole else "partial"
    if len(top) > 1:
        return RecordingEvidence(
            recording_file, STATUS_UNKNOWN, None, None, (), (), top,
            f"fragment tied between {len(top)} equally good {kind} candidates",
        )
    chosen = top[0]
    anchored = tuple(sorted({
        w for s in segments for w in s.matched_words
        if chosen.first_word <= w <= chosen.last_word
    }))
    reason = (
        "fragment matches a whole sentence" if is_whole
        else "fragment placed at its single best match (no whole sentence)"
    )
    return RecordingEvidence(
        recording_file, STATUS_PLACED, chosen.first_word, chosen.last_word,
        anchored, (), (), reason,
    )


def build_evidence(
    recording_file: str,
    segments: Sequence[SegmentEvidence],
    sentence_ranges: Sequence[tuple[int, int]],
    settings: EvidenceSettings,
    override: Optional[Decision] = None,
) -> RecordingEvidence:
    """Decide a recording's placement evidence from its segments."""
    automatic = _automatic_evidence(recording_file, segments, sentence_ranges, settings)
    if override is None:
        return automatic
    return _apply_override(recording_file, segments, automatic, override)


def _apply_override(
    recording_file: str,
    segments: Sequence[SegmentEvidence],
    automatic: RecordingEvidence,
    override: Decision,
) -> RecordingEvidence:
    """A person's choice beats every automatic rule (D25)."""
    if override.kind == KIND_UNKNOWN:
        return RecordingEvidence(
            recording_file, STATUS_UNKNOWN, None, None, (), (),
            automatic.candidates, "decision file: marked unknown",
        )
    first = override.first_word
    last = override.last_word if override.last_word is not None else first
    anchored = tuple(sorted({
        w for s in segments for w in s.matched_words if first <= w <= last
    }))
    return RecordingEvidence(
        recording_file, STATUS_PLACED, first, last, anchored, (), (),
        "decision file: position chosen by a person", from_decision=True,
    )


def _automatic_evidence(
    recording_file: str,
    segments: Sequence[SegmentEvidence],
    sentence_ranges: Sequence[tuple[int, int]],
    settings: EvidenceSettings,
) -> RecordingEvidence:
    unique_words = {w for s in segments for w in s.matched_words}
    if 1 <= len(unique_words) <= settings.short_fragment_words:
        candidates = _merge_candidates(segments)
        if candidates:
            return _fragment_evidence(
                recording_file, segments, sentence_ranges, candidates
            )
    best = _best_region(segments)
    if not best:
        return _unknown(recording_file, "no matched words")

    anchored = tuple(sorted({w for s in best for w in s.matched_words}))
    total = len({w for s in segments for w in s.matched_words})
    share = len(anchored) / total
    if share < settings.min_dominance:
        return _unknown(
            recording_file,
            f"no dominant region: best share {share:.3f} "
            f"< {settings.min_dominance:.3f}",
        )

    in_best = {s.segment_id for s in best}
    ignored = tuple(
        s.segment_id
        for s in segments
        if s.matched_words and s.segment_id not in in_best
    )
    return RecordingEvidence(
        recording_file=recording_file,
        status=STATUS_PLACED,
        first_word=anchored[0],
        last_word=anchored[-1],
        anchored_words=anchored,
        ignored_segments=ignored,
        candidates=(),
        reason=f"dominant region holds {share:.3f} of matched words",
    )
