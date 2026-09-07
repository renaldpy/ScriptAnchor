import json
import pickle

from pathlib import Path
from dataclasses import asdict


from engine.segment_builder import build_segment
from engine.transcript_collection_storage import load_transcript_corrections



MASTER_DATABASE = "Data/master_database.pkl"

RAW_RESULTS_DIRECTORY = "Meta/Raw_Results"

OUTPUT_METADATA = "Data/segment_metadata.pkl"

OUTPUT_JSON = "Meta/segment_metadata.json"



def segment_metadata():

    with open(
        MASTER_DATABASE,
        "rb"
    ) as f:

        database = pickle.load(f)



    # -----------------------------------
    # Project-specific correction layer.
    # Applied inside build_segment() below, between normalization
    # (US/UK + number, via canonicalize_text) and vocabulary/alignment.
    # Returns {} if no corrections file exists yet for this project.
    # -----------------------------------

    corrections = load_transcript_corrections()



    metadata=[]


    index=0



    for file in sorted(
        Path(
            RAW_RESULTS_DIRECTORY
        ).glob("*.json")
    ):


        with open(
            file,
            encoding="utf8"
        ) as f:

            raw=json.load(f)



        for segment in raw["segments"]:

            meta = build_segment(
                segment_id=index,
                recording_file=raw["audio_file"],
                text=segment["text"],
                database=database,
                corrections=corrections,
            )

            metadata.append(meta)

            index+=1



    with open(
        OUTPUT_METADATA,
        "wb"
    ) as f:

        pickle.dump(
            metadata,
            f
        )



    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf8"
    ) as f:

        json.dump(
            [
                asdict(x)
                for x in metadata
            ],
            f,
            indent=4,
            ensure_ascii=False,
        )



    print(
        "Created",
        len(metadata),
        "segments"
    )



if __name__=="__main__":
    segment_metadata()