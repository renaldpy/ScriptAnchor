import json


with open("Data/aligned_metadata.json", "r", encoding="utf-8") as f:
    data = json.load(f)


matched = 0
failed = 0


previous_position = -1


for segment in data:

    if segment["matched"]:
        matched += 1

        position = segment["master_start"]

        # Check ordering
        if position < previous_position:
            print(
                "WARNING: backwards jump",
                segment["id"]
            )

        previous_position = position

    else:
        failed += 1
        print(
            "FAILED:",
            segment["id"],
            segment["anchor"]
        )


print("\nResults")
print("----------------")
print("Matched:", matched)
print("Failed:", failed)