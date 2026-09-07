import pickle
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATABASE = "Data/master_database.pkl"

with open(DATABASE, "rb") as f:
    db = pickle.load(f)

scores = sorted(
    db.word_idf.items(),
    key=lambda x: x[1],
    reverse=True,
)

print("\nTop 50 Rarest Words\n")

for word_id, score in scores[:50]:
    print(
        f"{db.id_to_word[word_id]:20} {score:.4f}"
    )