"""
debug_master_narration_divergence.py  (v3)

v1 checked whether each canonical token's TEXT plausibly matched its
mapped raw word -- false positive on 'have' vs 'had' (a legitimate
irregular-verb normalization), because short irregular pairs share no
substring/prefix for the heuristic to catch.

v2 switched to a purely structural check: does the COUNT of raw words
referenced 2+ times equal the surplus? That's necessary but NOT
sufficient -- it can pass even when the WRONG raw word is
over-referenced (verified against a synthetic reproduction of exactly
this failure: a '50%' -> 'fifty'+'percent' expansion whose second
token got mis-attributed to the FOLLOWING raw word instead of being
pinned back to '50%'; the aggregate counts happened to still match,
so v2 wrongly reported "structurally consistent").

v3 adds the actually decisive check: canonicalize each raw word IN
ISOLATION and compare how many tokens IT ALONE produces against how
many canonical tokens the full-document mapping actually credits to
it. This requires no guessing about what a "plausible" transformation
looks like -- a raw word's own standalone token count is ground
truth for what it should be referenced by. A simple non-expanding
normalization (e.g. 'had' -> 'have') still produces exactly 1 token
in isolation, so this does NOT reproduce v1's false positive; an
expansion produces N tokens in isolation and should be referenced
exactly N times in the full mapping -- any other value pinpoints the
exact bug location with certainty.

Caveat: canonicalizing a word in isolation can behave slightly
differently than in full sentence context (e.g. sentence-initial
capitalization). This mainly matters for the very first word of the
transcript; expansion triggers (digits/%/$/hyphen/apostrophe) are
normally context-independent, so this is a minor caveat, not a
reason to distrust a real mismatch found mid-document.

Usage:
    python debug/debug_master_narration_divergence.py "RECORDINGS/New Recording 222(1).m4a"
"""

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.recording_loader import load_all_recordings
from utils.canonical_pipeline import canonicalize_text

RAW_RESULTS_DIR = "Meta/Raw_Results"


def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_master_narration_divergence.py <recording_file>")
        sys.exit(1)

    target_recording_file = sys.argv[1]

    print(f"Loading recordings from {RAW_RESULTS_DIR}...")
    recordings = load_all_recordings(RAW_RESULTS_DIR)

    match = [r for r in recordings if r.recording_file == target_recording_file]
    if not match:
        print(f"No recording found with recording_file == {target_recording_file!r}")
        print("Available recording_file values (first 20):")
        for r in recordings[:20]:
            print(f"  - {r.recording_file}")
        sys.exit(1)

    recording = match[0]

    narration_words = [
        word
        for segment in recording.segments
        for word in segment.words
    ]

    narration_text = " ".join(word.word for word in narration_words)

    result, _ = canonicalize_text(narration_text)
    canonical_words = result.canonical_words
    canonical_mapping = result.canonical_mapping

    max_raw_index = len(narration_words) - 1
    surplus = len(canonical_words) - len(narration_words)

    print(f"narration_words : {len(narration_words)} entries")
    print(f"canonical_words : {len(canonical_words)} entries "
          f"(surplus: {surplus:+d})")
    print()

    in_range_mapping = [
        r for r in canonical_mapping
        if isinstance(r, int) and 0 <= r <= max_raw_index
    ]
    out_of_range = [
        (i, r) for i, r in enumerate(canonical_mapping)
        if not (isinstance(r, int) and 0 <= r <= max_raw_index)
    ]

    actual_counts = Counter(in_range_mapping)

    # -----------------------------------
    # The decisive check: does each raw word's OWN standalone
    # canonicalization match how many times it's actually referenced
    # in the full-document mapping?
    # -----------------------------------

    mismatches = []

    for i, word in enumerate(narration_words):
        single_result, _ = canonicalize_text(word.word)
        expected_count = len(single_result.canonical_words)
        actual_count = actual_counts.get(i, 0)

        if expected_count != actual_count:
            mismatches.append((i, word.word, expected_count, actual_count))

    print(f"Out-of-range canonical_mapping entries: {len(out_of_range)}")
    for i, r in out_of_range[:20]:
        print(f"  canonical[{i}] = {canonical_words[i]!r} -> raw_index={r} "
              f"(max valid is {max_raw_index})")

    print()
    print(f"Raw words whose standalone token count doesn't match how many "
          f"times they're actually referenced: {len(mismatches)}")
    for i, word, expected, actual in mismatches[:20]:
        canonical_indices = [
            idx for idx, r in enumerate(canonical_mapping) if r == i
        ]
        canonical_text = [canonical_words[idx] for idx in canonical_indices]
        print(
            f"  narration_words[{i}] = {word!r}: canonicalizes to "
            f"{expected} token(s) alone, but referenced {actual}x in the "
            f"full mapping -> {canonical_text}"
        )

    print()
    if not mismatches and not out_of_range:
        print("No mismatches found -- every raw word's standalone token "
              "count matches its actual reference count, and nothing maps "
              "out of range. If run_phase1.py still fails, the bug is "
              "likely elsewhere.")
        return

    print("*** ROOT CAUSE ***")
    print("The raw word(s) listed above are where canonical_mapping "
          "diverges from what canonicalize_text() itself says should "
          "happen for that word. An under-referenced word (actual < "
          "expected) is missing a canonical token it should have gotten "
          "credited with; an over-referenced word (actual > expected) is "
          "wrongly credited with a token that actually belongs to a "
          "NEIGHBORING word (usually the immediately preceding "
          "under-referenced one -- check pairs of adjacent mismatches "
          "above). The fix belongs in utils/canonical_pipeline.py's "
          "canonical_mapping construction, specifically wherever it "
          "handles the expansion these word(s) are producing.")


if __name__ == "__main__":
    main()