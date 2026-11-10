"""
Shared Phase 1 input loaders.

The pickled pipeline outputs and the per-recording WhisperX results are
read here so every Phase 1 runner builds its RecordingInput list the same
way.
"""

import pickle
from pathlib import Path

from engine.phase1_timeline import RecordingInput
from engine.recording_placement import collect_anchors
from utils.io import transcript_path
from utils.models import Recording, RecordingAlignment

SEGMENT_ALIGNMENTS_PATH = Path("Data/segment_alignments.pkl")
SEGMENT_METADATA_PATH = Path("Data/segment_metadata.pkl")
ALIGNMENTS_PATH = Path("Data/alignment_debug.pkl")
RAW_RESULTS_DIR = Path("Meta/Raw_Results")


def load_by_id(path: Path, id_field: str) -> dict[int, object]:
    with open(path, "rb") as handle:
        items = pickle.load(handle)
    return {getattr(item, id_field): item for item in items}


def build_inputs(
    recordings: list[Recording],
    recording_alignments: dict[str, RecordingAlignment],
) -> list[RecordingInput]:
    segment_alignments = load_by_id(SEGMENT_ALIGNMENTS_PATH, "segment_id")
    alignments = load_by_id(ALIGNMENTS_PATH, "segment_id")
    segment_metadata = load_by_id(SEGMENT_METADATA_PATH, "id")

    inputs = []
    for recording in recordings:
        anchors, _skipped = collect_anchors(
            recording, segment_alignments, alignments, segment_metadata,
        )
        inputs.append(
            RecordingInput(
                recording=recording,
                recording_alignment=recording_alignments.get(recording.recording_file),
                anchors=tuple(anchors),
                transcript_file=transcript_path(recording.recording_file),
            )
        )
    return inputs
