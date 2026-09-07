"""
engine/editorial_timeline.py

Phase 1, Step 6: Editorial Resolution.

============================================================
Whole-recording placement (see
engine/recording_timeline_layout.py's docstring)
============================================================
Since Step 4 places one WHOLE recording per block instead of
individual segments, there is nothing left for this stage to trim or
split -- every recording that reaches here keeps its full
[timeline_start, timeline_end) span exactly as Step 4 placed it. What
this stage still does is rank recordings that compete for overlapping
script content, and label each one accordingly:

    single_available -- nothing else overlaps this recording at all
    primary          -- the best-ranked recording covering this part
                         of the script
    alternate        -- a recording that lost out to a primary for
                         (at least part of) the same script content

Per this project's own Step 8 design (its very first version, still
the operating principle): overlapping/duplicate recordings are NEVER
deleted here. "Both may be valid takes... the editor can then inspect
both." Every recording that had a usable placement is preserved in
the output; Step 8 (engine/track_assignment.py) is what actually
separates primaries and alternates onto different tracks. This module
only decides ranking, not survival.

============================================================
Why this is GREEDY SCHEDULING, not transitive clustering
============================================================
An earlier version of this module grouped recordings into clusters of
TRANSITIVELY-connected overlaps (if A overlaps B, and B overlaps C,
put all three in one cluster) and picked a single primary per
cluster. That's wrong whenever a chain's ends don't actually overlap
each other: if A spans words [100,130], B spans [125,160], and C
spans [155,190], A and C don't overlap AT ALL -- there's no real
competition between them -- but the old clustering still forced them
into one group. If C (not A) won that group's ranking, A had no
primary to align to on export, since it doesn't overlap C -- a real
failure hit on real multi-recording data (dozens of "no overlapping
primary found" errors), not a theoretical edge case.

The fix: process recordings in evidence-ranked order (verified first,
then higher confidence), and accept each one as PRIMARY only if it
doesn't overlap any recording ALREADY accepted as primary; otherwise
it's an ALTERNATE. In the A/B/C example above, A and C both become
primary (neither actually competes with the other), while only B --
which genuinely overlaps both -- becomes an alternate. This also
makes it structurally guaranteed, not just empirically likely, that
every alternate overlaps at least one primary: an alternate is ONLY
ever created because it collided with something already in the
(never-shrinking) accepted-primaries list, and that same primary
remains in the list forever.

INPUT
    GlobalTimelineMap

OUTPUT
    EditorialTimeline

This module still does NOT:

    - open audio files
    - call WhisperX
    - run Edlib
    - generate candidates
    - verify alignments
    - change recording placements
    - move or stretch recordings
    - cut audio
    - create FFmpeg commands
    - create DaVinci tracks
    - attempt to fill gaps
    - recalculate master timing
    - discard any recording that had a usable placement
"""

from utils.models import (
    GlobalTimelineMap,
    TimelineSegment,
    EditorialTimeline,
    TimelineSelection,
)


def _confidence_or_zero(segment: TimelineSegment) -> float:
    return segment.confidence if segment.confidence is not None else 0.0


def _overlaps(a: TimelineSegment, b: TimelineSegment) -> bool:
    """
    Strict overlap, half-open interval convention (matches Step 5 and
    Step 8's identical convention elsewhere in this project): two
    recordings that merely touch (one ends exactly where the next
    begins) cover DIFFERENT script content and never count as
    overlapping.
    """
    return a.timeline_start < b.timeline_end and b.timeline_start < a.timeline_end


def _global_rank_key(segment: TimelineSegment):
    """
    Evidence-ranking sort key: verified beats unverified regardless
    of confidence, then higher confidence wins, then deterministic
    tie-break (recording filename, then segment_id) -- the same
    evidence priority this module has always used.
    """
    return (
        not segment.verified,
        -_confidence_or_zero(segment),
        segment.recording_file,
        segment.segment_id,
    )


def _assign_roles(segments: list[TimelineSegment]) -> dict[int, str]:
    """
    Greedy interval scheduling in evidence-ranked order -- see this
    module's top-of-file docstring for why this replaced transitive
    clustering. Returns {segment_id: reason}, where reason is
    "primary", "alternate", or "single_available".
    """

    ranked = sorted(segments, key=_global_rank_key)

    accepted_primaries: list[TimelineSegment] = []
    roles: dict[int, str] = {}

    for segment in ranked:

        collides_with_primary = any(
            _overlaps(segment, primary) for primary in accepted_primaries
        )

        if collides_with_primary:
            roles[segment.segment_id] = "alternate"
        else:
            accepted_primaries.append(segment)
            roles[segment.segment_id] = "primary"

    # Distinguish "single_available" (nothing else overlaps it, ever)
    # from "primary" (won against at least one real competitor) --
    # purely a debugging/reporting refinement. Doesn't affect Step 7:
    # both reasons are treated identically as "part of the primary
    # sequence" there.
    for primary in accepted_primaries:
        has_any_overlap = any(
            other is not primary and _overlaps(primary, other)
            for other in segments
        )
        if not has_any_overlap:
            roles[primary.segment_id] = "single_available"

    return roles


def build_editorial_timeline(
    global_map: GlobalTimelineMap,
) -> EditorialTimeline:
    """
    Rank every whole-recording placement and tag it single_available
    / primary / alternate. Every recording that had a usable
    placement is preserved in the output -- nothing is excluded here.
    Gaps come directly from Step 5's GlobalTimelineMap (no need to
    recompute them), represented explicitly with recording_file=None,
    same as before.
    """

    segments = global_map.segments
    roles = _assign_roles(segments)

    selections: list[TimelineSelection] = []

    for segment in segments:
        selections.append(
            TimelineSelection(
                start=segment.timeline_start,
                end=segment.timeline_end,
                recording_file=segment.recording_file,
                representative_segment_id=segment.segment_id,
                representative_verified=segment.verified,
                representative_confidence=segment.confidence,
                representative_score=segment.confidence,
                reason=roles[segment.segment_id],
            )
        )

    for gap in global_map.gaps:
        selections.append(
            TimelineSelection(
                start=gap.start,
                end=gap.end,
                recording_file=None,
                representative_segment_id=None,
                representative_verified=None,
                representative_confidence=None,
                representative_score=None,
                reason="missing_coverage",
            )
        )

    selections.sort(key=lambda s: (s.start, s.end))

    return EditorialTimeline(
        timeline_start=global_map.timeline_start,
        timeline_end=global_map.timeline_end,
        selections=selections,
    )