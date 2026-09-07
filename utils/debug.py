from utils.models import MasterDatabase


def ids_to_text(ids, database: MasterDatabase) -> str:
    """
    Convert word IDs back into readable text.
    Unknown IDs (-1) become <UNK>.
    """

    return " ".join(
        "<UNK>" if word_id == -1
        else database.id_to_word[word_id]
        for word_id in ids
    )


def master_window(
    database: MasterDatabase,
    start: int,
    radius: int = 10,
) -> str:
    """
    Return a small preview around a position in the master script.
    """

    begin = max(0, start - radius)
    end = min(database.word_count, start + radius)

    ids = database.master_word_ids[begin:end]

    return ids_to_text(ids, database)