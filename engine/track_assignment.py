"""
engine/track_assignment.py

Phase 1: assign placed recordings to audio tracks.

Rules (see the phase 1 spec):

    - Recordings are processed by timeline start, then file name, so
      the same input always gives the same layout.
    - Each recording goes on the LOWEST-numbered track where it does
      not overlap a clip already placed there.
    - Spans are half-open: a clip ending at t and one starting at t
      do not overlap, so they share a track.
    - No recording is ranked above another. Reason labels never
      affect the track choice.
    - Unmatched recordings are already positioned by the planner. They
      all go on ONE extra track, after the last placed track.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from utils.models import AudioClipPlan, TimelineTrackPlan, MultitrackTimelinePlan


@dataclass
class _TrackState:
    track_index: int
    clips: list[AudioClipPlan] = field(default_factory=list)
    last_end: float = float("-inf")

    def can_accept(self, clip: AudioClipPlan) -> bool:
        return self.last_end <= clip.timeline_start

    def accept(self, clip: AudioClipPlan) -> None:
        self.clips.append(clip)
        self.last_end = clip.timeline_end


def _placement_sorted(
    clips: Sequence[AudioClipPlan],
    order_key: Callable[[AudioClipPlan], object] | None,
) -> list[AudioClipPlan]:
    """
    Clips in placement order: (timeline_start, recording_file), or
    (timeline_start, order_key(clip), recording_file) when a key is given.
    """
    if order_key is None:
        return sorted(clips, key=lambda c: (c.timeline_start, c.recording_file))
    return sorted(
        clips,
        key=lambda c: (c.timeline_start, order_key(c), c.recording_file),
    )


def _lowest_free_track(
    tracks: list[_TrackState],
    clip: AudioClipPlan,
) -> _TrackState:
    """
    The first track, in index order, that can take the clip. Opens a
    new track when none can.
    """
    for track in tracks:
        if track.can_accept(clip):
            return track

    track = _TrackState(track_index=len(tracks))
    tracks.append(track)
    return track


def _plan_tracks(tracks: list[_TrackState]) -> list[TimelineTrackPlan]:
    return [
        TimelineTrackPlan(
            track_index=track.track_index,
            name=None,
            clips=track.clips,
        )
        for track in tracks
    ]


def _validate_no_overlap(tracks: list[TimelineTrackPlan]) -> None:
    """
    Defensive re-check of the core invariant. The scheduler above makes
    an overlap impossible by construction; this catches a bug in THIS
    module, not bad input.
    """
    for track in tracks:
        for previous, current in zip(track.clips, track.clips[1:]):
            if previous.timeline_end > current.timeline_start:
                raise AssertionError(
                    f"Track {track.track_index} holds overlapping clips "
                    f"{previous.recording_file} and {current.recording_file}"
                    f" -- a bug in assign_tracks(), not in the input."
                )


def assign_tracks(
    placed: Sequence[AudioClipPlan],
    unmatched: Sequence[AudioClipPlan] = (),
    order_key: Callable[[AudioClipPlan], object] | None = None,
) -> MultitrackTimelinePlan:
    """
    Lay placed recordings out across the lowest-numbered tracks where
    they fit, then put every unmatched clip on one extra track after
    them. Unmatched clips keep the timeline positions the planner gave
    them.

    order_key, when given, is a TIE-BREAK after the start time: clips
    with exactly equal timeline_start are placed in order_key order (the
    first placed gets the lowest free track); the recording name still
    breaks remaining ties. It applies to placed and unmatched clips
    alike. Keys must be comparable with each other; comparison errors
    are not caught. When None, the order is (timeline_start, name).

    Returns an empty MultitrackTimelinePlan (0.0/0.0, no tracks) when
    both inputs are empty.
    """
    tracks: list[_TrackState] = []

    for clip in _placement_sorted(placed, order_key):
        _lowest_free_track(tracks, clip).accept(clip)

    if unmatched:
        extra = _TrackState(track_index=len(tracks))
        tracks.append(extra)
        for clip in _placement_sorted(unmatched, order_key):
            extra.accept(clip)

    track_plans = _plan_tracks(tracks)
    _validate_no_overlap(track_plans)

    all_clips = list(placed) + list(unmatched)
    if not all_clips:
        return MultitrackTimelinePlan(timeline_start=0.0, timeline_end=0.0, tracks=[])

    return MultitrackTimelinePlan(
        timeline_start=min(clip.timeline_start for clip in all_clips),
        timeline_end=max(clip.timeline_end for clip in all_clips),
        tracks=track_plans,
    )
