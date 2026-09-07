"""
debug_master_narration_mapping.py

Standalone diagnostic: reproduces just the master-narration text
reconstruction + canonicalization step from run_phase1.py's
build_master_timeline(), then shows exactly where canonical_mapping's
raw-word indices first exceed len(narration_words) -- i.e. exactly
where canonicalize_text()'s own tokenization diverges from the
original per-word array it was reconstructed from.

Usage:
    python debug/debug_master_narration_mapping.py "RECORDINGS/New Recording 222(1).m4a"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.recording_loader import load_all_recordings
from utils.canonical_pipeline import canonicalize_text

RAW_RESULTS_DIR = "Meta/Raw_Results"


def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_master_narration_mapping.py <recording_file>")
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

    print(f"\nnarration_words: {len(narration_words)} entries")

    # Flag anything suspicious in the raw word list up front -- this
    # alone might be the whole answer.
    suspicious = [
        (i, w.word) for i, w in enumerate(narration_words)
        if " " in w.word.strip() or "\t" in w.word
    ]
    if suspicious:
        print(f"\n*** {len(suspicious)} narration_words entries contain internal "
              f"whitespace (a single WhisperX 'word' spanning multiple tokens) ***")
        for i, w in suspicious[:20]:
            print(f"  index {i}: {w!r}")

    placeholder_count = sum(
        1 for w in narration_words if w.start is None or w.end is None
    )
    if placeholder_count:
        print(f"\n{placeholder_count} narration_words entries are untimed "
              f"placeholders (no WhisperX timestamp).")

    narration_text = " ".join(word.word for word in narration_words)

    print(f"\nReconstructed narration_text length: {len(narration_text)} chars")

    result, _ = canonicalize_text(narration_text)
    canonical_words = result.canonical_words
    canonical_mapping = result.canonical_mapping

    print(f"canonical_words: {len(canonical_words)} entries")
    print(f"canonical_mapping: {len(canonical_mapping)} entries")

    if len(canonical_words) != len(canonical_mapping):
        print(f"\n*** canonical_words / canonical_mapping LENGTH MISMATCH: "
              f"{len(canonical_words)} vs {len(canonical_mapping)} ***")

    max_raw_index = len(narration_words) - 1

    # Find the first canonical index whose mapping value is out of range.
    first_bad = None
    for i, raw_index in enumerate(canonical_mapping):
        if not isinstance(raw_index, int) or raw_index < 0 or raw_index > max_raw_index:
            first_bad = i
            break

    if first_bad is None:
        print("\nNo invalid raw-word indices found -- mapping looks consistent.")
        return

    print(f"\n*** First invalid canonical_mapping entry at canonical index "
          f"{first_bad}: raw_index={canonical_mapping[first_bad]} "
          f"(max valid is {max_raw_index}) ***")

    # Show a window of context around the break: canonical side and
    # narration_words side, so the actual text causing the divergence
    # is visible directly.
    window = 8
    lo, hi = max(0, first_bad - window), min(len(canonical_words), first_bad + window)

    print(f"\n--- canonical_words[{lo}:{hi}] (canonical index -> mapping value) ---")
    for i in range(lo, hi):
        marker = "  <-- FIRST BAD" if i == first_bad else ""
        print(f"  [{i}] {canonical_words[i]!r} -> raw_index={canonical_mapping[i]}{marker}")

    # Where did the mapping values stop tracking a simple +1-per-token
    # increment? That's usually the real divergence point, which can
    # be a bit before first_bad if several canonical tokens in a row
    # share the same (still-valid) raw index due to a merge.
    print(f"\n--- narration_words around the last valid raw_index ---")
    last_valid_raw = max(
        (r for r in canonical_mapping[:first_bad] if isinstance(r, int) and 0 <= r <= max_raw_index),
        default=0,
    )
    nlo, nhi = max(0, last_valid_raw - window), min(len(narration_words), last_valid_raw + window)
    for i in range(nlo, nhi):
        w = narration_words[i]
        print(f"  [{i}] {w.word!r} (start={w.start}, end={w.end})")

    all_invalid = [
        i for i, r in enumerate(canonical_mapping)
        if not isinstance(r, int) or r < 0 or r > max_raw_index
    ]
    print(f"\nTotal invalid canonical_mapping entries: {len(all_invalid)}")
    print(f"Invalid canonical indices: {all_invalid[:30]}")


if __name__ == "__main__":
    main()