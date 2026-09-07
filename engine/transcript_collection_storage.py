"""
Phase 3: Persistence for project-specific transcript corrections.

Corrections are stored per-project as a pickle file:

    {tuple(original_tokens): corrected_tokens}

There is intentionally no shared/global correction store. `path`
defaults to a project-relative "Data/transcript_corrections.pkl",
matching how the rest of this pipeline resolves its Data/*.pkl files
(see build_master_database.py, build_segment_metadata.py,
build_segment_alignment.py) -- each project runs from its own working
directory, so two projects never see each other's corrections unless
you deliberately point them at the same path.
"""

import pickle
from pathlib import Path

from utils.models import TranscriptCorrection

DEFAULT_CORRECTIONS_PATH = "Data/transcript_corrections.pkl"

CorrectionsDict = dict[tuple[str, ...], list[str]]


def load_transcript_corrections(path: str = DEFAULT_CORRECTIONS_PATH) -> CorrectionsDict:
    """Load this project's corrections dict. Returns {} if no file exists yet."""
    file_path = Path(path)
    if not file_path.exists():
        return {}

    with open(file_path, "rb") as f:
        return pickle.load(f)


def save_transcript_corrections(
    corrections: CorrectionsDict,
    path: str = DEFAULT_CORRECTIONS_PATH,
) -> None:
    """Persist the full corrections dict for this project, overwriting the previous file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "wb") as f:
        pickle.dump(corrections, f)


def upsert_correction(
    correction: TranscriptCorrection,
    path: str = DEFAULT_CORRECTIONS_PATH,
) -> CorrectionsDict:
    """
    Add a new correction, or update an existing one that has the same
    `original_tokens`. The tuple key is the correction's identity, so
    a dict naturally prevents duplicates: adding the same
    original_tokens twice just overwrites the previous corrected_tokens.
    """
    corrections = load_transcript_corrections(path)
    corrections[tuple(correction.original_tokens)] = list(correction.corrected_tokens)
    save_transcript_corrections(corrections, path)
    return corrections