import pickle

with open("Data/master_database.pkl", "rb") as f:

    db = pickle.load(f)

print(db.version)

print(db.word_count)

print(db.vocabulary_size)

print(db.master_word_ids[:20])

print(db.id_to_word[:20])

print(db.search_index[3])