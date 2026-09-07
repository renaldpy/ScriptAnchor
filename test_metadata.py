import pickle
from pipeline.build_segment_metadata import segment_metadata

segment_metadata()


with open(
    "Data/segment_metadata.pkl",
    "rb"
) as f:

    metadata = pickle.load(f)


segment = metadata[0]


print(segment["text"])

print(segment["word_ids"])

print(segment["ngrams"][3][:5])