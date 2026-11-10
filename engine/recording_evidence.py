"""Placement evidence for one recording (gap B, D17-D20).

Pure module: plain data in, plain data out.  This step implements the
region rule (D20).  Fragment and tie handling (D17-D19) and the decisions
file override (D25) are added later; ``sentence_ranges`` and ``override``
are accepted now so the call signature stays stable.

Region rule: a region is a chain of segments (audio order) whose matched
script words increase: each segment's first matched word is >= the previous
chain segment's last matched word.  Segments are not required to be adjacent,
so a stray segment in the middle of a recording does not split the main
region in two.  The chain with the most matched words (ties: highest total
confidence) decides placement if its share of all matched words reaches
``min_dominance``.  Every other segment that has matches is ignored for
placement and listed in ``ignored_segments``.  Segments without matched words
belong to no region and are not reported as ignored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

STATUS_PLACED = "placed"
STATUS_UNKNOWN = "unknown"

# Chosen from the 134 recordings in Data/segment_alignments.pkl: 128 have a
# best-chain share of 1.0 and the other six (one stray segment each) lie
# between 0.82 and 0.984.  Two equal regions give 0.5.  0.6 is a clear
# majority that sits well below every real recording and above a tie.
DEFAULT_MIN_DOMINANCE = 0.6
DEFAULT_SHORT_FRAGMENT_WORDS = 4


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


Region = tuple[SegmentEvidence, ...]


def _chain_key(chain: Region) -> tuple[int, float]:
    return (sum(len(s.matched_words) for s in chain), sum(s.confidence for s in chain))


def _best_region(segments: Sequence[SegmentEvidence]) -> Region:
    """Heaviest chain of segments whose matched words increase in script order."""
    matched = [s for s in segments if s.matched_words]
    chains: list[Region] = []
    for i, segment in enumerate(matched):
        best_prefix: Region = ()
        for j in range(i):
            fits = matched[j].matched_words[-1] <= segment.matched_words[0]
            if fits and _chain_key(chains[j]) > _chain_key(best_prefix):
                best_prefix = chains[j]
        chains.append(best_prefix + (segment,))
    return max(chains, key=_chain_key, default=())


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


def build_evidence(
    recording_file: str,
    segments: Sequence[SegmentEvidence],
    sentence_ranges: Sequence[tuple[int, int]],
    settings: EvidenceSettings,
    override=None,
) -> RecordingEvidence:
    """Decide a recording's placement evidence from its segments."""
    best = _best_region(segments)
    if not best:
        return _unknown(recording_file, "no matched words")

    total = sum(len(s.matched_words) for s in segments)
    share = _chain_key(best)[0] / total
    if share < settings.min_dominance:
        return _unknown(
            recording_file,
            f"no dominant region: best share {share:.3f} "
            f"< {settings.min_dominance:.3f}",
        )

    anchored = tuple(sorted(w for s in best for w in s.matched_words))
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
