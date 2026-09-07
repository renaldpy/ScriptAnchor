import json
from rapidfuzz import fuzz


METADATA_FILE = "Data/recording_metadata.json"
MASTER_FILE = "Data/master_index.json"

SEARCH_WINDOW = 300
MIN_SCORE = 70


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_master_words(master_index):
    return [
        item["word"]
        for item in master_index
    ]


def find_anchor_match(
        anchor,
        master_words,
        cursor
):

    anchor_words = anchor.split()

    anchor_length = len(anchor_words)

    best_score = 0
    best_position = None


    # Search only forward
    end_limit = min(
        len(master_words) - anchor_length,
        cursor + SEARCH_WINDOW
    )


    for i in range(cursor, end_limit):

        window = master_words[
            i:i + anchor_length
        ]

        candidate = " ".join(window)

        


        score = fuzz.ratio(
            anchor,
            candidate
        )


        if score > best_score:
            best_score = score
            best_position = i


    return best_position, best_score



# -----------------------------
# Load data
# -----------------------------

metadata = load_json(
    METADATA_FILE
)

master_index = load_json(
    MASTER_FILE
)


master_words = get_master_words(
    master_index
)



# -----------------------------
# Alignment
# -----------------------------

cursor = 0


for segment in metadata:

    position, score = find_anchor_match(
        segment["anchor"],
        master_words,
        cursor
    )


    if position is not None and score >= MIN_SCORE:

        segment["matched"] = True

        segment["master_start"] = position

        segment["master_end"] = (
            position +
            segment["word_count"]
        )

        segment["confidence"] = round(
            score,
            2
        )


        # move forward
        cursor = segment["master_end"]


    else:

        print(
            "Failed:",
            segment["id"],
            segment["anchor"]
        )



# -----------------------------
# Save results
# -----------------------------

with open(
    "Data/aligned_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4,
        ensure_ascii=False
    )


print("Alignment complete")