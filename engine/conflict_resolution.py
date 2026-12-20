"""
engine/conflict_resolution.py

Turns an editor's saved conflict decisions into a revised clip list: a
word-position-to-real-time lookup over each recording's own Anchors
(engine.recording_placement.Anchor), then the splice itself.
"""

from __future__ import annotations

from typing import Optional, Sequence

from engine.recording_placement import Anchor
from utils.models import AudioClipPlan


def word_time(anchors: Sequence[Anchor], master_word: int) -> Optional[float]:
    best: Optional[Anchor] = None
    for anchor in anchors:
        if anchor.master_word != master_word:
            continue
        if best is None or anchor.weight > best.weight:
            best = anchor
    return best.recording_time if best is not None else None


def timeline_position(
    clip: AudioClipPlan, anchors: Sequence[Anchor], master_word: int
) -> Optional[float]:
    time = word_time(anchors, master_word)
    if time is None:
        return None
    return clip.timeline_start + (time - clip.source_start)
