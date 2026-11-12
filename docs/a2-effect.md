# A2 effect: boundary fix measured on saved data

## Method

`refine_boundary` is a pure function of a saved traceback, so nothing was re-matched and nothing under Data/, Meta/ or Exports/ was written. The fixed function was applied in memory to every Alignment in `Data/alignment_debug.pkl`, and patched copies of the SegmentAlignments (new master_start/master_end) were made with `dataclasses.replace`. Phase 1 (`build_all_recording_alignments`, `collect_anchors`, `build_phase1_timeline`) was then run in memory twice, with the stored and the patched segment alignments. Script: `tools/measure_a2_effect.py`.

## Segment ranges and word coverage

- Segments whose range changes: 155 of 603
- Master words covered by a segment interval, before: 2187 / 2930 (74.6%)
- Master words covered by a segment interval, after: 2892 / 2930 (98.7%)

## Placement differences (Phase 1, in memory)

- Placed recordings: before 134, after 134; unmatched: before 0, after 0
- Recordings whose start moves by more than 0.001 s: 0 of 134
- Max start change: 0.000 s
- Recordings that change track: 0
- Recordings whose master_first_word/master_last_word change: 55
- Speaking rate (words/s): before 2.1308, after 2.1308
- Track count: before 10, after 10
- Timeline end (s): before 1376.497, after 1376.497

### 10 largest start changes

| Recording | Start before (s) | Start after (s) | Change (s) |
|---|---|---|---|
| New Recording 208.m4a | 0.000 | 0.000 | +0.000 |
| New Recording 209.m4a | 15.769 | 15.769 | +0.000 |
| New Recording 210.m4a | 15.549 | 15.549 | +0.000 |
| New Recording 211(1).m4a | 42.908 | 42.908 | +0.000 |
| New Recording 211.m4a | 483.340 | 483.340 | +0.000 |
| New Recording 212(1).m4a | 516.238 | 516.238 | +0.000 |
| New Recording 212.m4a | 51.515 | 51.515 | +0.000 |
| New Recording 213(1).m4a | 523.106 | 523.106 | +0.000 |
| New Recording 213.m4a | 68.627 | 68.627 | +0.000 |
| New Recording 214(1).m4a | 101.337 | 101.337 | +0.000 |

## Would run_phase1.py output differ from the October 23 baseline?

No for placement timing: no start time or track changes, so the clip positions in the exports (OTIO/XMEML) and the speaking rate would be identical in this in-memory comparison. The master extent (master_first_word/master_last_word) of 55 recording(s) differs, and it is written into the Phase 1 .otio clip metadata (whisperx_alignment.master_first_word/master_last_word), so the metadata of those 55 clip(s) WOULD change after a matcher re-run. Today's outputs are unaffected because the pickles were not rebuilt.
Unverified: a real rebuild with the matcher (assumed to leave tracebacks unchanged, since refine_boundary runs after alignment), and the bytes of the regenerated export files.
