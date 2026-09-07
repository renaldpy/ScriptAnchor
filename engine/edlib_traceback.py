"""
engine/edlib_traceback.py
"""

from utils.models import TracebackStep


def parse_cigar(cigar: str) -> list[tuple[int, str]]:
    """
    Parse an Edlib CIGAR string ("3X3=4I") into [(length, op), ...].
    Not provided in the original source -- reconstructed here only so
    this module is runnable for testing. If your project already has
    a real parse_cigar (e.g. in engine/cigar.py), keep using that one;
    this is a drop-in equivalent.
    """
    import re
    return [
        (int(length), op)
        for length, op in re.findall(r"(\d+)([=XID])", cigar)
    ]


def build_traceback(
    alignment_result,
    segment_words: list[str],
    master_words: list[str],
    candidate_start,
) -> list[TracebackStep]:
    """
    Converts an Edlib alignment into TracebackStep objects.

    Parameters
    ----------
    alignment_result : EdlibAlignment
        The result of engine.edlib_alignment.align_window(). Callers
        (evaluate_window) are responsible for only calling this with
        an alignment_result whose `is_valid` is True -- this function
        does not re-check it, by design (see the "Correct Control
        Flow" section of the accompanying analysis: validity is a
        single decision made once, in evaluate_window, not
        re-verified at every downstream stage).

    segment_words
        Query words.

    master_words
        Window extracted from the master script (the *local*,
        window-relative word list -- not the full master script).

    candidate_start
        Absolute master-script index of master_words[0]. Used to
        convert Edlib's window-relative indices (alignment_result.start,
        and the running `windows_index` cursor below) into absolute
        master-script positions.

    Returns
    -------
    list[TracebackStep]

    Coordinate correctness (verified against real Edlib output):
    `alignment_result.start`/`end` are 0-indexed *relative to
    master_words*, and `end` is inclusive. `windows_index` starts at
    `alignment_result.start` (correctly skipping any leading
    unaligned/"unused_left" master words) and `candidate_start +
    windows_index` correctly converts each step to an absolute
    master-script position.
    """

    cigar = alignment_result.cigar

    if cigar is None:
        return []

    operations = parse_cigar(cigar)

    traceback = []

    segment_index = 0

    windows_index = alignment_result.start

    for length, operation in operations:

        for _ in range(length):

            if operation in ("=", "X", "I"):

                if segment_index >= len(segment_words):
                    raise IndexError(
                        f"Segment index {segment_index} out of range."
                    )

            if operation in ("=", "X", "D"):

                if windows_index >= len(master_words):
                    raise IndexError(
                        f"Master index {windows_index} out of range."
                    )

            if operation == "=":

                traceback.append(
                    TracebackStep(
                        segment_index=segment_index,
                        master_index=candidate_start + windows_index,

                        segment_word=segment_words[segment_index],
                        master_word=master_words[windows_index],

                        operation="MATCH",
                    )
                )

                segment_index += 1
                windows_index += 1

            elif operation == "X":

                traceback.append(
                    TracebackStep(
                        segment_index=segment_index,
                        master_index=candidate_start + windows_index,

                        segment_word=segment_words[segment_index],
                        master_word=master_words[windows_index],

                        operation="SUBSTITUTE",
                    )
                )

                segment_index += 1
                windows_index += 1

            elif operation == "I":

                traceback.append(
                    TracebackStep(
                        segment_index=segment_index,
                        master_index=-1,

                        segment_word=segment_words[segment_index],
                        master_word=-1,

                        operation="INSERT",
                    )
                )

                segment_index += 1

            elif operation == "D":

                traceback.append(
                    TracebackStep(
                        segment_index=-1,
                        master_index=candidate_start + windows_index,

                        segment_word=-1,
                        master_word=master_words[windows_index],

                        operation="DELETE",
                    )
                )

                windows_index += 1

            else:

                raise ValueError(
                    f"Unsupported CIGAR operation: {operation}"
                )

    return traceback