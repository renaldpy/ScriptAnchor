from utils.models import (
    AlignmentStatistics,
    SegmentMetadata,
    TracebackStep,
    EdlibAlignment,
    MasterDatabase
)


def compute_sentence_coverage(
    database,
    master_start: int,
    segment_word_count: int,
) -> float:
    """
    Measure how much of the master sentence is covered
    by the segment's aligned span.

    Coverage is based on positional overlap, not
    MATCH/SUBSTITUTE counts.

    Examples
    --------
    Master sentence:
        artificial intelligence

    Segment:
        artificial intelligence
        -> 1.0

    Segment:
        artificial
        -> 0.5

    Segment:
        artificial intelligence is something else
        -> 0.4
    """

    # -----------------------------------
    # Sentence containing alignment start
    # -----------------------------------

    sentence_id = database.master_sentence_ids[
        master_start
    ]

    sentence_start, sentence_end = (
        database.sentence_ranges[sentence_id]
    )

    sentence_length = (
        sentence_end
        - sentence_start
        + 1
    )

    # -----------------------------------
    # Segment span in master coordinates
    # -----------------------------------

    segment_start = master_start

    segment_end = (
        master_start
        + segment_word_count
        - 1
    )

    # -----------------------------------
    # Overlap between segment span
    # and sentence span
    # -----------------------------------

    covered_start = max(
        segment_start,
        sentence_start,
    )

    covered_end = min(
        segment_end,
        sentence_end,
    )

    covered_words = max(
        0,
        covered_end
        - covered_start
        + 1,
    )

    # -----------------------------------
    # Coverage
    # -----------------------------------

    denominator = max(
        sentence_length,
        segment_word_count,
        1,
    )

    return covered_words / denominator


def compute_alignment_statistics(
    traceback: list[TracebackStep],
    segment: SegmentMetadata,
    alignment_result: EdlibAlignment,
    master_words: list[str],
    database: MasterDatabase,
    absolute_window_start: int,
) -> AlignmentStatistics:

    if not alignment_result.is_valid:
        # This function assumes a real Edlib path (alignment_result.start/
        # end are real ints) -- that assumption is what caused the
        # original int-None TypeError. The single, authoritative place
        # that decides whether an alignment_result is usable is the
        # caller (evaluate_window / evaluate_long_segment), which must
        # check is_valid and never call this function otherwise. This
        # is a defense-in-depth contract check, not a new recovery path:
        # if it ever fires, that's a bug in a caller, not a normal
        # runtime condition to handle gracefully.
        raise ValueError(
            "compute_alignment_statistics() called with an invalid "
            "EdlibAlignment (is_valid=False). Callers must check "
            "alignment_result.is_valid and skip invalid results before "
            "reaching this function."
        )

    matches = 0
    substitutions = 0
    insertions = 0
    deletions = 0
    unknown = 0

    longest_run = 0
    current_run = 0

    for step in traceback:

        if step.operation == "MATCH":
            matches += 1
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
            if step.operation == "SUBSTITUTE":
                substitutions += 1
            elif step.operation == "INSERT":
                insertions += 1
            elif step.operation == "DELETE":
                deletions += 1
            if step.segment_word == -1 or step.master_word == -1:
                unknown += 1

    total_words = max(len(segment.word_ids), 1)

    word_error_rate = (substitutions + insertions + deletions) / total_words

    match_ratio = matches / total_words

    master_start = (
        absolute_window_start
        + alignment_result.start
    )

    coverage = compute_sentence_coverage(
        database,
        master_start,
        total_words,
    )

    window_length = len(master_words)

    aligned_window_length = (alignment_result.end - alignment_result.start + 1)

    unused_left = alignment_result.start

    unused_right = (window_length - alignment_result.end - 1)

    if aligned_window_length > 0:
        window_compactness = (matches / aligned_window_length)
    else:
        window_compactness = 0.0

    return AlignmentStatistics(
        matches=matches,
        substitutions=substitutions,
        insertions=insertions,
        deletions=deletions,
        unknown=unknown,
        total_segment_words=total_words,
        longest_match_run=longest_run,
        match_ratio=round(match_ratio, 4),
        coverage=round(coverage, 4),
        word_error_rate=round(word_error_rate, 4),
        window_length=window_length,
        aligned_window_length=aligned_window_length,
        unused_left=unused_left,
        unused_right=unused_right,
        window_compactness=round(window_compactness, 4),
    )