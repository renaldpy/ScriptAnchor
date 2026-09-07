"""
debug_master_timeline_origin.py

Diagnoses why the earliest-placed clip on the master timeline might
not correspond to the earliest words of the master script.

The master timeline's coordinate system is anchored ENTIRELY to
whichever ONE recording Step 3B selected as the timing reference
(dedicated master narration, or -- as in run_phase1.py's current
auto-select fallback -- the single recording with the best coverage
of the master script). "Timeline time 0" means "the start of THAT
recording's own real audio", not "master word 0 of the script".

If the reference recording's own RecordingAlignment.first_word is NOT
0 (or close to it), master words before that point have NO possible
timing evidence anywhere in the system -- MasterTimeline.
time_for_word() returns None for every one of them, so ANY recording
that ONLY covers that earlier stretch of script gets
`placement=None` and is silently excluded from Step 4 onward.
Whatever recording happens to be temporally earliest WITHIN the
reference's own covered range then becomes "first" on the resulting
real-time timeline, regardless of its actual position in the script.

This script surfaces that directly: it prints the reference
recording's own first_word/last_word span, compares it against the
TRUE minimum first_word across every recording alignment (i.e. which
recording(s) actually contain the earliest master-script content),
and reports whether those recording(s) ended up with a usable
placement at all.

Usage:
    python debug/debug_master_timeline_origin.py "RECORDINGS/New Recording 222(1).m4a"

(pass the reference/master-narration recording_file exactly as it
appears in your Step 3B log line -- copy it verbatim, including
backslashes, to avoid a lookup miss)
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RECORDING_ALIGNMENTS = "Data/recording_alignments.pkl"
RECORDING_PLACEMENTS = "Data/recording_placements.pkl"


def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_master_timeline_origin.py <reference_recording_file>")
        sys.exit(1)

    reference_file = sys.argv[1]

    with open(RECORDING_ALIGNMENTS, "rb") as f:
        alignments = pickle.load(f)

    try:
        with open(RECORDING_PLACEMENTS, "rb") as f:
            placements = pickle.load(f)
    except FileNotFoundError:
        print(f"(note: {RECORDING_PLACEMENTS} not found -- placement status "
              f"below will be unavailable, only word-range info shown)")
        placements = []

    placements_by_file = {p.recording_file: p for p in placements}

    reference = next(
        (a for a in alignments if a.recording_file == reference_file), None
    )

    if reference is None:
        print(f"No RecordingAlignment found for {reference_file!r}.")
        print("Available recording_file values (first 20):")
        for a in alignments[:20]:
            print(f"  - {a.recording_file}")
        sys.exit(1)

    print(f"Reference (master narration) recording: {reference_file}")
    print(f"  first_word = {reference.first_word}")
    print(f"  last_word  = {reference.last_word}")
    print(f"  coverage   = {reference.coverage}")
    print(f"  confidence = {reference.confidence}")
    print()

    global_min = min(alignments, key=lambda a: a.first_word)

    print(f"Global minimum first_word across all {len(alignments)} recording "
          f"alignments: {global_min.first_word} "
          f"(from {global_min.recording_file!r})")
    print()

    if global_min.first_word < reference.first_word:

        print("*** The reference narration does NOT cover the true start of "
              "the script. ***")
        print(
            f"    Master words 0..{reference.first_word - 1} "
            f"({reference.first_word} word(s)) have NO timing evidence "
            f"anywhere in the system -- MasterTimeline.time_for_word() "
            f"returns None for every one of them, so any recording covering "
            f"ONLY that range cannot be placed, regardless of how good its "
            f"own alignment is."
        )
        print()
        print(
            f"    Recording(s) whose OWN first_word is earlier than the "
            f"reference's ({reference.first_word}):"
        )

        earlier = sorted(
            (a for a in alignments if a.first_word < reference.first_word),
            key=lambda a: a.first_word,
        )

        for a in earlier[:20]:
            placement = placements_by_file.get(a.recording_file)
            if placement is not None:
                status = f"PLACED at timeline_start={placement.timeline_start:.3f}"
            else:
                status = "NOT PLACED (no usable anchors -- expected, per above)"
            print(
                f"      {a.recording_file}: first_word={a.first_word} "
                f"last_word={a.last_word}  -> {status}"
            )

        if len(earlier) > 20:
            print(f"      ... and {len(earlier) - 20} more")

        print()
        print(
            "    To fix: the master timeline can only ever cover script "
            "content within the reference narration's own span. Either "
            "find/record a narration that genuinely covers word 0 onward "
            "(ideal), or accept that content before word "
            f"{reference.first_word} will remain a real, honestly-reported "
            "gap under this design."
        )

    else:
        print(
            "The reference narration DOES cover the true start of the "
            "script (its first_word is the global minimum, or ties it). "
            "The earliest-placed clip not matching script-opening content "
            "likely has a different cause -- e.g. outlier rejection "
            "discarding early anchors, or the reference narration itself "
            "reading out of strict script order near its own start (check "
            "for a similar 'comes AFTER ... but maps to an EARLIER master "
            "position' warning for the reference recording itself in your "
            "Step 2 log)."
        )

    # -----------------------------------
    # Broader context: how many recordings got placed at all, and how
    # does their first_word distribution compare to the reference's
    # own coverage window? A large cluster of unplaced recordings
    # whose first_word/last_word falls entirely outside
    # [reference.first_word, reference.last_word] is the same root
    # cause showing up at scale, not a separate problem.
    # -----------------------------------

    print()
    outside_reference_range = [
        a for a in alignments
        if a.last_word < reference.first_word or a.first_word > reference.last_word
    ]
    print(
        f"Recordings whose ENTIRE alignment range falls outside the "
        f"reference's own [{reference.first_word}, {reference.last_word}] "
        f"coverage window: {len(outside_reference_range)} / {len(alignments)}"
    )
    print(
        "(these structurally cannot receive ANY usable anchor under the "
        "current single-reference design, regardless of their own "
        "alignment quality)"
    )


if __name__ == "__main__":
    main()