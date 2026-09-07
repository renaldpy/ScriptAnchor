import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.lemmatizer import lemmatize_tokens



words = [
    "costs",
    "died",
    "survived",
    "keeps",
    "friends",
    "engineers",
]

print(lemmatize_tokens(words))