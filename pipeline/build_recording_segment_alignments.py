import pickle
import json
from dataclasses import asdict

from engine.recording_loader import load_all_recordings
from engine.recording_segment_alignment_builder import build_all_recording_alignment_views


MASTER_DATABASE = "Data/master_database.pkl"
SEGMENT_ALIGNMENTS = "Data/segment_alignments.pkl"
RAW_RESULTS_DIRECTORY = "Meta/Raw_Results"

OUTPUT = "Data/recording_segment_alignments.pkl"
OUTPUT_JSON = "Meta/recording_segment_alignments.json"


def build():

    with open(MASTER_DATABASE, "rb") as f:
        database = pickle.load(f)

    with open(SEGMENT_ALIGNMENTS, "rb") as f:
        segment_alignments = pickle.load(f)

    recordings = load_all_recordings(RAW_RESULTS_DIRECTORY)

    views = build_all_recording_alignment_views(
        recordings, segment_alignments, database,
    )

    with open(OUTPUT, "wb") as f:
        pickle.dump(views, f)

    with open(OUTPUT_JSON, "w", encoding="utf8") as f:
        json.dump(
            [asdict(v) for v in views],
            f,
            indent=4,
            ensure_ascii=False,
        )

    print()
    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Recordings                 : {len(views)}")
    print(f"With a usable RecordingAlignment: "
          f"{sum(1 for v in views if v.recording_alignment is not None)}")
    print(f"Fully unmatched             : "
          f"{sum(1 for v in views if v.recording_alignment is None)}")
    print("=" * 80)


if __name__ == "__main__":
    build()