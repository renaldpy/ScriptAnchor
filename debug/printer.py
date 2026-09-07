from utils.debug import ids_to_text


def print_header(title):
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def print_segment(segment):

    print_header("SEGMENT")

    print(f"ID        : {segment.id}")
    print(f"Words     : {len(segment.canonical_words)}")
    print()

    print(segment.text)


def print_candidates(candidates):

    print_header("TOP CANDIDATES")

    for i, candidate in enumerate(candidates, start=1):

        print(f"\n#{i}")

        print(f"Start      : {candidate.start}")
        print(f"Vote Score : {candidate.score:.2f}")
        print(f"Evidence   : {candidate.matches}")


def print_alignment(alignment, database):
    best_alignment = alignment[0]

    print_header("BEST ALIGNMENT")

    if best_alignment is not None:
        print(f"Similarity : {best_alignment.similarity:.2f}")
        print(f"Start      : {best_alignment.candidate.start}")

        start = best_alignment.candidate.start

        end = min(
            database.word_count,
            start + 25
        )

        ids = database.master_word_ids[start:end]

        print()
        print(ids_to_text(ids, database))
    else:
        print("NO ALIGNMENT FOUND")


def print_evidence(alignment, database):
    alignment = alignment[0]
    print_header("EVIDENCE")

    if alignment is not None:
        for evidence in alignment.candidate.evidence:

            gram = ids_to_text(
                evidence.gram_ids,
                database
            )

            print(
                f"{gram:<35}"
                f"weight={evidence.weight:6.2f}   "
                f"master={evidence.master_position}"
            )

    else:
        print("NO EVIDENCE FOUND")