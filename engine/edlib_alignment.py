"""
engine/edlib_alignment.py

Runs a single Edlib HW (infix) alignment of a segment against one
candidate master-script window.

See docs/edlib_hw_semantics.md for the empirical basis of the
`is_valid` contract implemented here.
"""

import edlib

from utils.models import EdlibAlignment


def align_window(
    segment_words: list[str],
    master_words: list[str],
) -> EdlibAlignment:
    """
    Align segment_words (query) against master_words (target window)
    using Edlib's HW (infix) mode.

    Always returns an EdlibAlignment -- never None, never raises.
    `is_valid` is the single, explicit signal for whether this result
    can be used downstream (traceback / statistics / scoring):

      is_valid=True
          Edlib found a real alignment path. This includes GENUINELY
          BAD alignments (e.g. an all-insertion "10I" CIGAR against a
          short, unrelated window) -- those are valid Edlib results
          and are left for the scoring stage to rank poorly. `start`
          and `end` are real, 0-indexed-into-master_words integers.

      is_valid=False
          Edlib could not construct any alignment path at all. Verified
          empirically: this happens if and only if `segment_words` or
          `master_words` is empty. In that situation Edlib may still
          compute a numeric `editDistance` (e.g. 10, for a 10-word
          query against an empty target -- "align everything as an
          insertion against nothing"), but `cigar` and the path `start`
          come back as None because there is no path to construct.
          `start`/`end` are set to None here rather than propagated as
          -1 or 0, so a caller that forgets to check `is_valid` fails
          loudly on a None comparison rather than silently computing
          garbage from a fabricated position.
    """

    if not segment_words or not master_words:
        return EdlibAlignment(
            edit_distance=None,
            cigar=None,
            start=None,
            end=None,
            is_valid=False,
        )

    result = edlib.align(
        segment_words,
        master_words,
        mode="HW",
        task="path",
    )

    if result["cigar"] is None or not result["locations"]:
        # Defensive: not observed with the current unbounded (k=-1)
        # call, but this is also what happens if a max edit distance
        # is ever introduced and exceeded.
        return EdlibAlignment(
            edit_distance=result.get("editDistance"),
            cigar=None,
            start=None,
            end=None,
            is_valid=False,
        )

    # result["locations"][0] is, empirically, the (start, end) pair
    # that Edlib's returned `cigar` actually corresponds to -- not an
    # arbitrary tie among several equally-scored end positions. When
    # there are multiple tied end positions (e.g. an all-insertion
    # result, which is equally "valid" ending anywhere), the FIRST
    # entry is consistently the one whose target[start:end+1] slice is
    # self-consistent with the CIGAR's target-consumption count.
    start, end = result["locations"][0]

    return EdlibAlignment(
        edit_distance=result["editDistance"],
        cigar=result["cigar"],
        start=start,
        end=end,
        is_valid=True,
    )