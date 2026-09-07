"""
engine/track_assignment.py

Phase 1, Step 8: Track Assignment and Duplicate Layout.

Step 7 (engine/audio_clip_planner.py) produced flat AudioClipPlans --
source range + timeline range per selected region, with no notion of
which ones can coexist. Step 6 already decided which recording WINS
each region; clips arriving here can still legitimately overlap each
other (an alternate take Step 6 didn't pick for a given region is
never generated as a clip in the first place, but two clips that each
won DIFFERENT, overlapping regions of two DIFFERENT recordings are
both real and both need to survive).

This module answers:

    Which audio track should each clip occupy so overlapping/
    duplicate recordings remain simultaneously available as separate
    takes, while clips that don't conflict share one track?

The core guarantee:

    No two clips assigned to the same track may overlap in timeline
    time.

This is standard greedy interval partitioning, half-open interval
convention (Step 8.11), with a secondary same-recording preference so
clips from one physical recording land on one track when possible
(Step 8.14), matching Step 5's END-before-START-at-equal-timestamp
sweep convention already used for conflict detection.

Track selection priority, per Step 8.44:
    1. Track must be temporally compatible (no overlap).
    2. Prefer a track already containing the same recording_file.
    3. Among those, prefer whichever track's last clip ends latest.
    4. If none contain the same recording, use the compatible track
       whose last clip ends latest.
    5. Tie-break by lowest track_index.
    6. Create a new track only if no existing track qualifies.

This module explicitly does NOT:

    - run WhisperX, Edlib, or regenerate any alignment
    - change RecordingPlacement or AudioClipPlan (source/timeline
      ranges are copied through unmodified)
    - stretch media or render audio
    - cut files with FFmpeg
    - generate Resolve XML, OTIO, or AAF
    - choose new winners among recordings (Step 6 already did that --
      overlapping clips here are laid out side by side, never scored
      against each other or deleted)
    - invent missing clips or fill gaps
    - decide real DAW track names ("A1", "PRIMARY", ...) -- track
      names stay None; that's an export-layer decision

INPUT
    list[AudioClipPlan]

OUTPUT
    MultitrackTimelinePlan
"""

from utils.models import AudioClipPlan, TimelineTrackPlan, MultitrackTimelinePlan


class _TrackState:
    """
    Mutable scheduling state for one track while assign_tracks() is
    running. Not a public model -- TimelineTrackPlan is the immutable
    result built from this afterward. `recording_files` is a set
    purely so the same-recording preference check
    (`clip.recording_file in track.recording_files`) is O(1) instead
    of scanning `clips` on every candidate clip.
    """

    __slots__ = ("track_index", "clips", "last_end", "recording_files")

    def __init__(self, track_index: int):
        self.track_index = track_index
        self.clips: list[AudioClipPlan] = []
        self.last_end: float = float("-inf")
        self.recording_files: set[str] = set()

    def accept(self, clip: AudioClipPlan) -> None:
        self.clips.append(clip)
        self.last_end = clip.timeline_end
        self.recording_files.add(clip.recording_file)


# At an identical timeline_start, a non-alternate clip is processed
# (and therefore gets first claim on the lowest-numbered compatible
# track) before an "alternate" one. Without this, the plain
# shorter-duration-first tiebreak below could let an alternate claim
# Track 0 ahead of the primary it's alternating with, whenever the
# alternate happens to be the shorter of the two -- functionally
# harmless (both still end up on separate tracks) but produces a
# confusing labeling: Track 0 is supposed to read as "the main
# sequence." Any other reason value (e.g. from an older Step 6) is
# treated as non-alternate, preserving prior behavior for it.
_ALTERNATE_PRIORITY = 1
_DEFAULT_PRIORITY = 0


def _sort_key(clip: AudioClipPlan):
    """
    Deterministic clip ordering (Step 8.19): by timeline position
    first (so the sweep below is a simple left-to-right pass), then
    primary-before-alternate at ties (see _ALTERNATE_PRIORITY above),
    then recording_file and source_start purely to keep ties
    reproducible across runs -- these last two don't affect
    scheduling correctness, only tie-break stability.
    """
    reason_priority = (
        _ALTERNATE_PRIORITY if clip.reason == "alternate" else _DEFAULT_PRIORITY
    )
    return (
        clip.timeline_start,
        reason_priority,
        clip.timeline_end,
        clip.recording_file,
        clip.source_start,
    )


def _find_best_track(
    tracks: list[_TrackState],
    clip: AudioClipPlan,
) -> _TrackState | None:
    """
    Apply the Step 8.44 priority order among existing tracks. Returns
    None if no existing track can accept this clip (caller creates a
    new one).

    Half-open interval convention (Step 8.11): a track is compatible
    exactly when `track.last_end <= clip.timeline_start` -- a clip
    that starts exactly where the last one on a track ends is fine,
    matching the same boundary semantics already used for coverage
    merging in Step 5.
    """

    compatible = [
        track for track in tracks
        if track.last_end <= clip.timeline_start
    ]

    if not compatible:
        return None

    same_recording = [
        track for track in compatible
        if clip.recording_file in track.recording_files
    ]

    # Prefer a same-recording track when one exists; otherwise choose
    # among all compatible tracks. Either way, prefer the LATEST
    # last_end (keeps the layout compact -- Step 8.22 -- by favoring
    # whichever track was most recently in use), tie-broken by lowest
    # track_index for determinism.
    pool = same_recording if same_recording else compatible

    return sorted(
        pool,
        key=lambda track: (-track.last_end, track.track_index),
    )[0]


def _validate_no_overlap(tracks: list[TimelineTrackPlan]) -> None:
    """
    Defensive re-check of the core Step 8 invariant (Step 8.32/8.50).
    The scheduling loop above should make this impossible by
    construction -- this exists to catch a bug in THIS module, not to
    validate caller input. A failure here means assign_tracks() is
    broken, not that the clips were bad.
    """

    for track in tracks:
        for previous, current in zip(track.clips, track.clips[1:]):
            if previous.timeline_end > current.timeline_start:
                raise AssertionError(
                    f"Track {track.track_index} contains overlapping "
                    f"clips despite the scheduler's own invariant -- "
                    f"this is a bug in assign_tracks(), not in the "
                    f"input data: "
                    f"{previous.recording_file} "
                    f"[{previous.timeline_start:.3f}, "
                    f"{previous.timeline_end:.3f}) overlaps "
                    f"{current.recording_file} "
                    f"[{current.timeline_start:.3f}, "
                    f"{current.timeline_end:.3f})."
                )


def maximum_simultaneous_clips(clips: list[AudioClipPlan]) -> int:
    """
    The largest number of clips simultaneously active at any single
    instant, using the same half-open [start, end) convention as the
    rest of this module (an END event is processed before a START at
    an identical timestamp, so two clips that merely touch don't
    count as overlapping -- matching Step 5's sweep convention).

    This is the theoretical minimum number of tracks a correct
    interval-partitioning scheduler can produce (Step 8.37) -- useful
    as an independent test oracle for assign_tracks(), NOT computed
    from Step 5's GlobalTimelineMap.conflicts (those only count
    cross-recording overlap; a same-recording overlap still needs a
    second track here -- see Step 8.18).
    """

    if not clips:
        return 0

    START, END = 1, 0  # END sorts first at an equal timestamp

    events = []
    for clip in clips:
        events.append((clip.timeline_start, START))
        events.append((clip.timeline_end, END))

    events.sort(key=lambda event: (event[0], event[1]))

    active = 0
    peak = 0

    for _, kind in events:
        if kind == END:
            active -= 1
        else:
            active += 1
            peak = max(peak, active)

    return peak


def count_overlap_regions(clips: list[AudioClipPlan]) -> int:
    """
    Number of distinct, merged timeline intervals where 2+ clips are
    simultaneously active, regardless of recording identity. Purely a
    debug/reporting statistic (Step 8.31/8.47) -- NOT used by
    assign_tracks() itself, and NOT the same thing as Step 5's
    conflicts (which only count cross-recording overlap).

    A continuous stretch stays ONE region even if which specific
    clips are overlapping changes partway through (e.g. A+B overlap,
    then B ends just as C starts so it's B+C, with the active count
    never truly dropping below 2) -- only a moment where fewer than 2
    clips are genuinely active splits one region from the next.

    All deltas at the SAME timestamp are summed before the threshold
    is checked, rather than checking after each individual event.
    This matters because this pipeline routinely produces clips whose
    boundaries land exactly on each other (Step 6's atomic decision
    regions are built from touching boundaries by construction, so
    downstream AudioClipPlans very often have one clip's end equal to
    another's start). Checking per-event instead of per-timestamp
    would see a phantom momentary dip below 2 between processing an
    END and a coincident START -- at the exact boundary instant the
    ending clip is already excluded (half-open [start, end)) and the
    starting clip is already included, so nothing real drops out; an
    event-by-event check would still count that instant as a region
    break and wrongly split one continuous overlap into two.
    """

    if not clips:
        return 0

    delta_by_time: dict[float, int] = {}

    for clip in clips:
        delta_by_time[clip.timeline_start] = (
            delta_by_time.get(clip.timeline_start, 0) + 1
        )
        delta_by_time[clip.timeline_end] = (
            delta_by_time.get(clip.timeline_end, 0) - 1
        )

    active = 0
    regions = 0
    in_region = False

    for time in sorted(delta_by_time):

        active += delta_by_time[time]

        if active >= 2 and not in_region:
            regions += 1
            in_region = True
        elif active < 2 and in_region:
            in_region = False

    return regions


def assign_tracks(
    clips: list[AudioClipPlan],
) -> MultitrackTimelinePlan:
    """
    Lay every clip out across the minimum number of tracks such that
    no two clips on the same track overlap, preferring to keep clips
    from the same recording on the same track when that doesn't
    violate the no-overlap invariant.

    Deterministic: the same input list, in any order, produces the
    same MultitrackTimelinePlan, because clips are always processed
    in the same sorted order (Step 8.19) and every tie-break rule
    above is total.

    Returns an empty-but-valid MultitrackTimelinePlan (0.0/0.0
    extent, no tracks) if `clips` is empty.
    """

    if not clips:
        return MultitrackTimelinePlan(
            timeline_start=0.0,
            timeline_end=0.0,
            tracks=[],
        )

    ordered = sorted(clips, key=_sort_key)

    tracks: list[_TrackState] = []

    for clip in ordered:

        track = _find_best_track(tracks, clip)

        if track is None:
            track = _TrackState(track_index=len(tracks))
            tracks.append(track)

        track.accept(clip)

    track_plans = [
        TimelineTrackPlan(
            track_index=track.track_index,
            name=None,
            clips=track.clips,
        )
        for track in tracks
    ]

    _validate_no_overlap(track_plans)

    timeline_start = min(clip.timeline_start for clip in clips)
    timeline_end = max(clip.timeline_end for clip in clips)

    return MultitrackTimelinePlan(
        timeline_start=timeline_start,
        timeline_end=timeline_end,
        tracks=track_plans,
    )