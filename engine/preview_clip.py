"""
engine/preview_clip.py

Builds the ffmpeg argv for a throwaway, stream-copy preview trim --
never the refined export's deliverable (that stays reference-only, see
the overlap-compositing design doc). -ss/-to before -i: input seeking,
the normal placement for a -c copy trim.
"""

from __future__ import annotations


def ffmpeg_trim_args(source_path: str, start: float, end: float, out_path: str) -> list[str]:
    return [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-to", str(end),
        "-i", source_path,
        "-c", "copy",
        out_path,
    ]
