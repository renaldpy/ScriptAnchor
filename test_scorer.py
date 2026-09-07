from engine.scorer import score_alignment

master = (
    "According to the United Nations "
    "there are 193 recognized countries "
    "in the world."
)

segment = (
    "According to the United Nations "
    "there are 193 "
    "recognized countries in the world"
)

print(
    score_alignment(
        segment,
        master
    )
)