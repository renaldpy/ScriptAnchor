"""
engine/master_timing.py

============================================================
Why this is a SEPARATE alignment problem from everything else
in this project
============================================================
Every other alignment in this codebase searches a short segment
inside a long master-script target -- an infix problem, mode="HW"
(engine/edlib_alignment.py's align_window()).

Here, both sequences represent (approximately) the WHOLE master
script: the narration's own transcript, and master_canonical_words
itself. Both must be fully consumed -- that's a global alignment
problem, mode="NW", not infix search. Verified empirically before
building this: NW's start/end/cigar semantics are otherwise identical
to HW's (start is always 0, end is always len(target)-1, since a
global alignment necessarily spans the entire target) -- so
engine/edlib_traceback.py's build_traceback() is reused UNCHANGED,
called with candidate_start=0.

NOTE: this also works correctly when the "narration" is only a
PARTIAL reading of the master script (e.g. the best-coverage fallback
recording selected when no dedicated full-script narration exists --
see run_phase1.py's _select_best_coverage_recording()). NW alignment
doesn't require full coverage to produce a valid result: master-script
portions the narration doesn't cover simply produce no MATCH/
SUBSTITUTE traceback steps there, so build_master_word_times() gives
them no entry at all -- which is exactly the correct "no timing
evidence" outcome, not a bug.

============================================================
Canonicalization responsibility
============================================================
This module does NOT re-implement canonicalize_text(). The caller is
responsible for running the narration's transcript through the SAME
canonicalization pipeline every other recording's text already goes
through, and supplying the resulting canonical_words +
canonical_mapping pair -- exactly the same pattern SegmentMetadata /
CanonicalResult already use elsewhere in this project. This module
only consumes that output; it doesn't produce it.

============================================================
What a missing master position means
============================================================
build_master_word_times() returns a mapping covering only the master
positions the narration transcript's MATCH/SUBSTITUTE traceback steps
actually reached AND for which a real timestamp exists. A master word
with no entry -- because the narration transcript skipped it (a
DELETE step), narration coverage doesn't extend that far, OR the
narration's own word-level timestamp for that position is missing
(WhisperX word-alignment failure; see engine/recording_loader.py's
placeholder-word handling) -- has genuinely unknown timing.
MasterTimeline.time_for_word() returns None for it, and callers must
treat that as "no timing evidence for this anchor," never fabricate a
value. This is the direct implementation of the spec's "do not add
fake timing assumptions."
"""

from utils.models import EdlibAlignment, RecordingWord

from engine.edlib_traceback import build_traceback


# --------------------------------------------------
# Pure-Python word-level Needleman-Wunsch aligner
# --------------------------------------------------
#
# Why not edlib here?
# edlib operates on byte sequences (alphabet 0-255).  When passed raw
# word strings it crashes with "more than 256 unique values" for any
# master script with a vocabulary larger than ~256 words.  The obvious
# workaround -- encoding each word as a 2-byte pair -- is also broken:
# edlib optimises at the *byte* level and freely splits 2-byte tokens
# across different CIGAR ops (e.g. emitting "1=1X" instead of "2X" for
# a substituted word, or crossing word-byte boundaries during I/D ops),
# so the byte-level CIGAR cannot be reliably decompressed back to
# word-level ops -- causing the IndexError we saw in build_traceback.
#
# The correct fix is a word-level aligner with no alphabet limit at all.
# Standard Needleman-Wunsch (global alignment, unit costs) over integer
# word IDs is O(m*n) in time and space.  For a master script of ~150
# words and a narration of similar length this is a trivial computation
# (~22 500 cells).  Even for 2 000-word scripts it completes in well
# under a second.

def _nw_align_words(
    query: list[str],
    target: list[str],
) -> tuple[str, int]:
    """
    Word-level Needleman-Wunsch global alignment.

    Costs: match=0, mismatch/substitution=1, insert/delete=1.
    Returns a CIGAR string using the same op codes as edlib:
      =   match
      X   substitution
      I   insertion  (extra word in query, not in target)
      D   deletion   (extra word in target, not in query)

    Works on arbitrary hashable elements; no alphabet size limit.
    """
    m = len(query)
    n = len(target)

    # DP table: dp[i][j] = min edit distance between query[:i] and target[:j]
    # Use flat list for speed.
    dp = [0] * ((m + 1) * (n + 1))

    for i in range(m + 1):
        dp[i * (n + 1)] = i          # i deletions from target side / insertions
    for j in range(n + 1):
        dp[j] = j                    # j insertions into query

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if query[i - 1] == target[j - 1] else 1
            dp[i * (n + 1) + j] = min(
                dp[(i - 1) * (n + 1) + (j - 1)] + cost,   # match / substitute
                dp[(i - 1) * (n + 1) + j] + 1,             # delete (I in query)
                dp[i * (n + 1) + (j - 1)] + 1,             # insert (D in target)
            )

    edit_distance = dp[m * (n + 1) + n]

    # Backtrace
    ops: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if query[i - 1] == target[j - 1] else 1
            if dp[i * (n + 1) + j] == dp[(i - 1) * (n + 1) + (j - 1)] + cost:
                ops.append("=" if cost == 0 else "X")
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i * (n + 1) + j] == dp[(i - 1) * (n + 1) + j] + 1:
            ops.append("I")
            i -= 1
        else:
            ops.append("D")
            j -= 1

    ops.reverse()

    # Run-length encode into CIGAR string
    if not ops:
        return "", edit_distance
    cigar_parts: list[str] = []
    run_op  = ops[0]
    run_len = 1
    for op in ops[1:]:
        if op == run_op:
            run_len += 1
        else:
            cigar_parts.append(f"{run_len}{run_op}")
            run_op  = op
            run_len = 1
    cigar_parts.append(f"{run_len}{run_op}")

    return "".join(cigar_parts), edit_distance


def align_master_narration(
    narration_canonical_words: list[str],
    master_canonical_words: list[str],
) -> EdlibAlignment:
    """
    Global (NW) alignment between the narration's canonicalized
    transcript and the master script.

    Uses a pure-Python word-level Needleman-Wunsch aligner (_nw_align_words)
    instead of edlib, because edlib's 256-unique-value alphabet limit
    makes it unusable for full master-script vocabularies.

    Same EdlibAlignment/is_valid contract as align_window():
    empty-sequence inputs -> is_valid=False, never None, never raises.
    """

    if not narration_canonical_words or not master_canonical_words:
        return EdlibAlignment(
            edit_distance=None, cigar=None, start=None, end=None, is_valid=False,
        )

    cigar, edit_distance = _nw_align_words(
        narration_canonical_words,
        master_canonical_words,
    )

    if not cigar:
        return EdlibAlignment(
            edit_distance=edit_distance, cigar=None, start=None, end=None, is_valid=False,
        )

    # NW global alignment always starts at position 0 of the target
    # and ends at the last target position (inclusive).
    return EdlibAlignment(
        edit_distance=edit_distance,
        cigar=cigar,
        start=0,
        end=len(master_canonical_words) - 1,
        is_valid=True,
    )



def build_master_word_times(
    master_canonical_words: list[str],
    narration_canonical_words: list[str],
    narration_canonical_mapping: list[int],
    narration_words: list[RecordingWord],
) -> dict[int, tuple[float, float]]:
    """
    Maps master word position -> (start, end) timestamp in the master
    reference narration.

    `narration_canonical_words` / `narration_canonical_mapping`: the
    narration's transcript already run through the existing
    canonicalization pipeline (see module docstring) --
    narration_canonical_mapping[i] is the index into `narration_words`
    that canonical word i came from (same pattern as
    SegmentMetadata.canonical_mapping).

    `narration_words`: the flat, ordered RecordingWord list (across
    every segment) from running the master narration's raw WhisperX
    JSON through Step 1's load_recording() -- this is where the real
    timestamps come from. Some entries may be untimed placeholders
    (start=None, end=None) -- see recording_loader.py -- when
    WhisperX's own word-level alignment failed for that word; those
    are explicitly skipped below rather than stored as fake evidence.

    Returns {} if the alignment itself is invalid (e.g. either
    sequence is empty) -- not an error, just "no timing available at
    all," consistent with is_valid's meaning elsewhere.
    """

    alignment_result = align_master_narration(
        narration_canonical_words, master_canonical_words,
    )

    if not alignment_result.is_valid:
        return {}

    traceback = build_traceback(
        alignment_result,
        narration_canonical_words,
        master_canonical_words,
        candidate_start=0,
    )

    word_times: dict[int, tuple[float, float]] = {}
    skipped_untimed = 0

    for step in traceback:
        if step.operation not in ("MATCH", "SUBSTITUTE"):
            # INSERT: extra narration word, no master position.
            # DELETE: master word the narration transcript is missing
            # -- genuinely no timing evidence, not filled in.
            continue

        narration_canonical_index = step.segment_index
        master_position = step.master_index

        raw_index = narration_canonical_mapping[narration_canonical_index]
        word = narration_words[raw_index]

        # A placeholder word (WhisperX word-alignment failure -- see
        # recording_loader.py) has no real timestamp. Storing it would
        # silently poison this master position with fake evidence;
        # skipping it leaves the position with no entry at all, which
        # is the correct "no timing evidence" outcome and matches how
        # every other gap in coverage is already represented here.
        if word.start is None or word.end is None:
            skipped_untimed += 1
            continue

        word_times[master_position] = (word.start, word.end)

    if skipped_untimed:
        print(
            f"  [master_timing] Skipped {skipped_untimed} master word "
            f"position(s) whose narration word had no WhisperX "
            f"timestamp -- left without timing evidence rather than "
            f"guessed."
        )

    return word_times


class MasterTimeline:
    """
    Clean lookup interface Step 3 depends on, decoupled from HOW the
    mapping was built (Option A vs Option B) -- Step 3 only needs to
    ask "what time is master word N?" and get an answer or None, per
    the spec's explicit requirement to separate "master word position"
    from "master timeline time."
    """

    def __init__(self, word_times: dict[int, tuple[float, float]]):
        self._word_times = word_times

    def time_for_word(self, position: int) -> float | None:
        """
        Returns the start timestamp for a master word position, or
        None if this position has no known timing. Never fabricates a
        value -- an unknown position is a real "no evidence" case that
        callers must handle explicitly, not a bug to paper over.
        """
        entry = self._word_times.get(position)
        return entry[0] if entry is not None else None

    @classmethod
    def from_narration(
        cls,
        master_canonical_words: list[str],
        narration_canonical_words: list[str],
        narration_canonical_mapping: list[int],
        narration_words: list[RecordingWord],
    ) -> "MasterTimeline":
        """Convenience constructor wrapping build_master_word_times()."""
        return cls(
            build_master_word_times(
                master_canonical_words,
                narration_canonical_words,
                narration_canonical_mapping,
                narration_words,
            )
        )