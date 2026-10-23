"""
utils/io.py

Small path/media helpers shared by run_alignment.py (which writes the
per-recording files) and the Phase 1 engine (which references them).
Kept here rather than in run_alignment.py because importing that
script loads the GPU models as a side effect.
"""

import os
import re
import subprocess
from pathlib import Path

TRANSCRIPTS_DIR = "Output/Transcripts"

PROBE_TIMEOUT_SECONDS = 30


def safe_stem(audio_file: str) -> str:
    """Recording filename stem with filesystem-unsafe characters replaced."""
    return re.sub(r"[^\w\-.() ]", "_", Path(audio_file).stem)


def transcript_path(audio_file: str) -> str:
    """One combined transcript .txt per recording, named after its stem."""
    return os.path.join(TRANSCRIPTS_DIR, f"{safe_stem(audio_file)}.txt")


def probe_duration(media_file: str) -> float | None:
    """
    Real container duration in seconds via ffprobe, or None if the file
    is missing/unreadable or ffprobe isn't on PATH. Callers decide what
    to fall back to -- this never guesses.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                # -i: a path from Raw_Results JSON starting with "-" must
                # never be parsed as an ffprobe option.
                "-i", media_file,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
        return float(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
