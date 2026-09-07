import pickle
from engine.candidate_generator import generate_candidates



with open("Data/master_database.pkl","rb") as f:
    database = pickle.load(f)



with open("Data/segment_metadata.pkl","rb") as f:
    metadata = pickle.load(f)



segment = metadata[0]


candidates = generate_candidates(
    segment,
    database
)


for c in candidates:

    print(c)