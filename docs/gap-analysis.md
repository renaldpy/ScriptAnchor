# Gap analysis

Phase 1 deliverable. No fixes are proposed here. Every number was computed from the data on 2026-11-09 unless marked **(unverified)**. Scratch scripts and extracted data live outside the repo, in the session scratchpad.

Sources: `PROJECT_VOICELINES_TEST.drt` (unzipped, 67 audio clips on 6 tracks, 24 fps, starts at 01:00:00:00), `Meta/Debug/phase1_report.txt` and `Exports/*.otio` (2026-10-23), `Data/segment_alignments.pkl` (603 segments), `Data/master_database.pkl` (2,930 canonical words, 382 sentences), and an in-memory re-run of the current `build_phase1_timeline` (read-only, nothing written to the repo).

## 0. Headline finding: the `.drt` is not the pipeline's output, and it is not what the pipeline would produce today

The re-run of the current code reproduces the Oct 23 report exactly: speaking rate 2.1308 w/s, 134 placed, 0 unmatched, 10 tracks of 43/36/25/16/4/2/2/2/2/2 clips. So the exports in `Exports/` are current for this code.

The `.drt` differs from it in four ways:

| | Current pipeline output | `PROJECT_VOICELINES_TEST.drt` |
|---|---|---|
| Recordings | 134 | **67** (every name is also in the pipeline output) |
| Which ones | all | **exactly the recordings with first master word < 1129 or >= 2337**, plus `305` (an out-of-order outlier). The 67 omitted recordings all have first words in 1129-2325. |
| Timeline length | 1,376.5 s | 855.0 s |
| Frame rate | 25 (placeholder in `run_phase1.py`) | 24 |
| Tracks | 10 | 6 (28/19/11/7/1/1 clips) |
| Start time agreement | n/a | 1 of 67 clips within 0.05 s of the pipeline. First 500 s: median +8.4 s later in the `.drt`. Tail (> 1100 s in the pipeline): 519-544 s earlier in the `.drt`, so a middle section was cut and the rest closed up. |
| Track agreement | n/a | 14 of 67 clips on the same track index |

Reading: the `.drt` looks like the same placement idea applied to a **subset** of recordings (the first ~38% and last ~20% of the script by position), with a slightly slower pace (roughly 5% fewer words per second) and a different track layout. Its filename says TEST. **How it was produced is not known (unverified)**; see decisions.md Q1.

What the `.drt` is, therefore, relative to "the 70%": it contains none of the middle of the script. The middle (script words ~1129-2325) is covered by the 67 recordings the `.drt` omits. The only `.drt` clip that reaches into it is `305`, an out-of-order outlier (section 2D).

## 1. Per-recording rationale (partial timeline = pipeline placements)

For each of the 134 recordings, the placement record is in `Meta/Debug/phase1_report.txt` (PLACEMENTS section: timeline start/end, anchor count, median drift) and in the in-memory `Phase1Timeline.placements` (also `master_first_word`, `master_last_word`, confidence, coverage, matched segments). The 67 `.drt` recordings are a subset of those.

| Field | Meaning in this pipeline | Distribution over 134 |
|---|---|---|
| anchors | matched words with timing, used to estimate offset | median 32.5; 20 below 10; 10 below 3 |
| offset | median of the first 3 anchors' implied starts | n/a |
| confidence | mean confidence of usable segment alignments | 10 below 0.8 |
| master range | `first_word`..`last_word` of usable segments | spans 1 to 925 words |
| drift | median distance of words from their script time | median 0.87 s, p90 2.68 s |

I did not write a per-recording table into this document. The full table is a reproducible output of `build_phase1_timeline`; I can emit it to `Meta/Debug/` once you say where it should live.

## 2. What is not on the timeline, by gap type

### A. Uncovered script

| Level | Not covered by any recording |
|---|---|
| Words | 743 of 2,930 (25.4%) in 138 runs. 456 of those words are in runs shorter than 10 words (words between or beside matched segments), 287 are in runs of 10 or more. |
| Sentences | 22 of 382 have no covered word (5.8%); 86 are partly covered (< 80%); 274 are covered >= 80% (71.7%). |

Three important qualifications:

- Coverage here is by segment interval `[master_start, master_end]`, so a word a speaker skipped inside a matched segment counts as covered. The 743 are words outside every matched interval.
- "Uncovered" means no verified alignment reaches it. It does **not** yet distinguish "nobody recorded it" from "recorded but the aligner failed to place it". I did not check the transcripts for those lines **(unverified)**.
- The spread is even: uncovered words per script decile are 113, 67, 50, 84, 97, 51, 88, 112, 61, 20.

Examples (canonical text):
- words 2262-2289, 28 words: "fully understand at the time. now define the boundaries of modern intelligence itself. the entire ai industry ..."
- words 364-389, 26 words: "... render light. movement. physics. all in real time. and unlike scientific compute ..."
- words 199-223, 25 words: "... of the most powerful corporations on earth we have to go back to the beginning ..."
- sentences with no coverage: sentence 2 "the united states and china.", sentence 45 "render light.", sentence 29 "but their idea sound ridiculous."

Relative to the `.drt`: it covers 46.2% of master words and 44.5% of sentences (>= 80%), because of the missing middle (section 0).

### B. Unplaced recordings

By the code's definition, **0 of 134** are unplaced. A recording is unmatched only when it has no `RecordingAlignment` or no anchors, and every recording has both. So "unplaced" is not where the gap is. The related weak spots:

- 36 recordings could not contribute to the speaking rate (too few anchors or too short a span), yet each was placed.
- 20 recordings have fewer than 10 anchors; 10 have fewer than 3.
- 18 recordings cover 4 words or fewer of the script. Examples: `215` (1 word in 6.0 s), `229(1)` (1 word in 13.7 s), `245`-`251` (2 words each, confidence 0.65), `262` (confidence 0.14, 1 word, 0.8 s).
- `reliable = False` occurs 0 times, so the reliability flag never fires.

Whether a 1-4 word recording belongs on the timeline at all is a decision, not a measurement.

### C. Unresolved overlaps

Takes of the same lines are everywhere. Segment coverage depth per master word: 0 takes: 743; 1: 805; 2: 1,057; 3: 225; 4: 61; 5: 19; 6 or more: 20. So 1,382 words (47.2%) are covered by two or more recordings.

- 26 of 106 take-number groups have more than one file (`N` and `N(1)`...).
- Pairs that start within about a second of each other on the timeline: `208` at 0.0 s and `307` at 1.1 s (both words 7-31); `286`/`287` (words 2462-2514); `300`/`301` (words 2764-2795).
- Nothing decides which take wins. The old decision step is deleted. `assign_tracks` puts all takes on separate tracks by lowest free index and states that no recording is ranked above another.

### D. Suspected wrong placements

- **Out-of-order or multi-region recordings: 6.** `228`, `228(1)`, `229`, `236(1)`, `273`, `305`. Their segments map to disjoint script regions in audio order. `305` claims words 2005-2929 (925 words) in a 25.7 s file; `228` claims 389 words in 33.6 s. The offset uses the three lowest-numbered master words, which are not the first words spoken, so these are probably misplaced.
- **Large drift:** `273` has 67.28 s median drift (it is also in the out-of-order list). `292` 5.12 s. Three more are between 4 s and 5 s: `225` 4.68 s, `263` 4.38 s, `269` 4.72 s. The 90th percentile is 2.68 s.
- **Low confidence: 10 recordings below 0.8**: `262` 0.14, `235(1)` 0.28, `245`-`251` 0.65 each, `285` 0.79.
- **`211`:** placed at 483.3 s while `211(1)` is at 42.9 s (the same take number). I did not check whether that is correct **(unverified)**.

### E. Other findings

- **The omitted middle:** 67 recordings, 1,181 s of audio, placed by the pipeline between 529 s and 1091 s. They are the only coverage for 832 master words (28.4%).
- **Frame rate:** `TIMELINE_FPS = 25.0` is marked PLACEHOLDER in `run_phase1.py`. The `.drt` is 24 fps.
- **Stray file:** `RECORDINGS/Master_Aligned_Audio.otio` sits next to the 134 recordings.
- **Stale artifacts:** six `Data/*.pkl` and about twelve `Meta/*.json`/`Meta/Debug/*` files are from a deleted segment-based pipeline (30 fps, 8 tracks, 153 decisions, 151 conflicts). They still look current by name.
- **All 603 segment alignments are `verified = True`.** Either failures are dropped before the pickle, or the verifier accepts everything **(unverified)**.
- **`Data/transcript_corrections.pkl` is missing**, so the correction step either wasn't run or stored elsewhere **(unverified)**.
- `errors.log` (2026-09-30) records a permanent CUDA out-of-memory failure for `313`. `313` now has a transcript and is placed.

## 3. Root causes, step by step

| Gap | Where information is lost | Why |
|---|---|---|
| A. Uncovered script | Step 0 / Step 3 | A line is absent if no recording reads it, or if the segment aligner returns no verified match. Which one applies is not recorded, so the pipeline cannot tell them apart. |
| B. Weak placement | Phase 1, `estimate_placement` | The offset is the median of at most 3 anchors. The reliability check (half of anchors inside 3 MAD) is computed over all anchors but is not stricter for few anchors: with 1-2 anchors it cannot fail. |
| C. No take decision | Phase 1 step after placement | The old Step 6 (`editorial_timeline.py`) was removed. `assign_tracks` is neutral by design. |
| D. Out-of-order recordings | Step 3 -> Phase 1 | `RecordingAlignment` collapses a recording to `first_word..last_word`; the traceback anchors are not checked for monotonic order, and the offset takes the 3 lowest master words. The diagnostic warning is printed but not stored. |
| D. Drift | `speaking_rate.py` | One median rate converts every word to seconds, so each take's own pace shows up as drift. |
| E. `.drt` mismatch | Unknown | Not produced by the current code. |

## 4. Completion metric

There is no single agreed definition yet (decisions.md Q2). I propose these, all computed from reproducible data:

| Metric | Definition | Current pipeline (134 placed) | `.drt` (67 clips) |
|---|---|---|---|
| M1 recordings on timeline | placed / total | 134/134 = 100% (vacuous: nothing is ever unplaced) | 67/134 = 50.0% |
| M2 word coverage | master words in a verified segment of a placed recording / 2,930 | 74.6% (2,187) | 46.2% (1,355) |
| M3 sentence coverage | sentences with >= 80% of words covered / 382 | 71.7% (274) | 44.5% (170) |
| M4 baseline agreement | recordings whose start is within 0.05 s of the pipeline | 100% by definition | 1/67 |
| M5 placement quality | median / p90 word drift | 0.87 s / 2.68 s | not computed |

M3 for the current pipeline (71.7%) and M2 (74.6%) are the closest figures to "roughly 70%+", but I have not matched either to what you meant. That is Q2.

## 5. What this analysis cannot tell yet

- What "the remaining 30%" is. Four readings are consistent with the data: (1) the 67 middle recordings the `.drt` lacks, 28.4% of master words; (2) the 25.4% of words no recording reaches; (3) the quality gap on weak/out-of-order placements; (4) selecting one take per region. They need different work.
- Whether the Oct export (134 recordings on 10 tracks) is already acceptable to you, or whether the `.drt` is the reference to match.

## 6. Update after user answers (D7-D10): what the editor did in the `.drt` files

Method change (D9): the `TEST` timeline is a worked example; the aim is its logic, not its positions. Sections 0 to 5 above compared pipeline positions to `TEST` and are superseded where they treat the `.drt` as a position target. Measured 2026-11-09 from `PROJECT_VOICELINES_TEST.drt` (67 clips) and `PROJECT_VOICELINES_FINAL.drt` (134 clips); the editor's rules below are **observed patterns, not confirmed intentions**.

| Observation | TEST (67 clips) | FINAL (134 clips) |
|---|---|---|
| Time order vs master-script order of each recording's first word: adjacent inversions | 2 of 66 | 3 of 133 |
| Same-track overlaps | 0 | 0 |
| A recording that continues past the previous one's script range: start minus previous end, median | 0.06 s (14 of 26 within 0.5 s) | 0.0 s (34 of 54 within 0.5 s) |
| Recording that re-reads the previous one's lines: start minus previous start, median | 0.29 s (20 of 24 within 3 s) | 0.29 s (45 of 53 within 3 s) |
| Pairs overlapping in time by more than 1 s: same script lines / different lines | 64 / 8 | 150 / 21 |
| Tracks (clips per track) | 6 (28/19/11/7/1/1) | 9 (55/38/18/12/3/3/2/2/1) |

Readings:
1. **Order is script order.** The editor puts recordings in the order of the script lines they read.
2. **Takes of the same lines are stacked, not chosen between.** Overlapping clips are almost always re-reads of the same lines, starting together (about 0.3 s apart) on different tracks. No take was dropped in favour of another in the 67 that exist.
3. **Continuations are butt-joined.** A recording that carries on from the previous one starts about when it ends. Time is therefore defined by **joining**, not by a clock or one global words-per-second rate.
4. This is the same *idea* the pipeline implements (script order, takes stacked on separate tracks). It differs in how time is computed: the pipeline converts script position to seconds with one global rate (2.1308 words/s), so errors accumulate and only 1 of 67 clip starts matched. The editor's joins are relative and cannot accumulate that error.
5. **Unexplained:** 16 consecutive pairs in `TEST` (26 in FINAL) are neither clean continuations nor clean retakes (partial overlap or out of order). Not yet understood **(unverified)**.
6. `TEST` is a subset of FINAL by recording: 40 of its 67 clips have identical start and track in FINAL. The 67 recordings it lacks sit at 553-1,190 s in FINAL.

Open as a consequence: what the editor does when two takes cover different amounts of the same line (partial overlap), and how a recording with no neighbour evidence gets a start time (decisions.md).

### 6b. Odd recordings, re-examined (2026-11-10)

Reading the segment alignments of the "out-of-order" recordings changes the section 2D diagnosis:

| Recording | Main region (segments, confidence) | Stray segment | Editor's placement |
|---|---|---|---|
| `305` | words 2871-2929 (7 segments, conf 1.0) | 1 segment at word 2005-2006, conf 0.285 | At the very end of the timeline, its end aligned with `306` (which covers 2908-2929). So the editor used the **main region**, not the lowest word 2005. |
| `273` | words 2127-2158 (conf mostly 1.0) | 1 segment at 1982-1984, conf 1.0 | Moved 148 s later than the pipeline's start (1,071 s vs 923 s). |
| `228` | words 1296-1335 and 1352 | 1 segment at 1684, conf 0.65 | 15 s later than the pipeline's start. |
| `228(1)`, `229` | words 862-1179, consistent with each other | n/a | Same relative spot as the pipeline (about +21 s everywhere). These two are probably fine. |

Root cause (read from the data, not yet proven in code): `RecordingAlignment.first_word/last_word` take the minimum and maximum over all segments, so **one stray low-confidence segment** stretches the recording's claimed range and corrupts the offset (the placement uses the three lowest master words). The recordings are not truly multi-region.

Also: the editor places 1-4 word recordings (`245`-`251`, `214`, `216(1)`, `230(1)`, `231(1)`) **in script order**, stacked with their takes. The one recording at the very end of both files is `262` (0.8 s, 1 word, conf 0.14), which fits "unused at the end". Not verified by the editor: whether `262` is unused or a real fragment.

### 6c. Order exceptions in the editor's files (2026-11-10)

Of 66 adjacent pairs in `TEST` (133 in FINAL), the pairs where script order breaks are exactly: `305` (stray segment at word 2005), `273` (stray segment at 1982) and `262` (unused fragment parked at the very end). Every other clip follows script order. With the stray segments set aside, the editor's order is strictly script order in both files.

## 7. Matching bug diagnosis (2026-11-10, read-only, no code changed)

Done with systematic-debugging, Phase 1 (root cause) and Phase 3 (hypothesis test). Nothing was fixed (D6).

### 7.1 Boundary collapse in `refine_boundary` (resolves R2 and R3)

- **Symptom:** `215` says a 17-word sentence the script contains whole, yet its segment (id 47) is stored as master words 1129-1129.
- **Evidence:** the saved traceback for segment 47 is perfect: 17 of 17 MATCH steps at master positions 1124-1140.
- **Root cause:** `engine/boundry_refinment.py`, lines 48-49 and 75-76. The IDF scoring is commented out and `word_score = 1` is a constant. The only way to reach `word_score > 1.0` is the digit boost (x1.5), so the only word the left and right scans accept as "reliable" is a digit. A segment containing a digit has both boundaries pinned to the digit (here the word "6" at 1129). Segments without a digit fall back to first/last MATCH and are correct.
- **Hypothesis test (all 603 segments):** the stored range differs from the traceback's first/last MATCH in exactly 155 segments, and all 155 contain a digit; 0 of the other 448 differ. 86 recordings are affected; 1,361 master words are lost to shrinking.
- **Consequence for the gap analysis:** with traceback ranges, word coverage goes from 2,187 (74.6%) to 2,892 (98.7%); uncovered words from 743 to 38. So **about 95% of the "25.4% uncovered script" in section 2A is this bug, not unrecorded lines.** (A3 is refuted; coverage here is by first-to-last matched word, as defined in section 2A.)
- **Not tested:** the effect on placement. Placement reads anchors from the traceback, so offsets are probably less affected, but `RecordingAlignment.first_word/last_word` (min/max of stored segment ranges), the layout diagnostic and any ordering use the shrunken ranges. Not yet measured **(unverified)**.
- **No test covers this module** (no file under `tests/` or the root `test_*.py` imports `refine_boundary`).

### 7.2 Related finding: `verified` is hard-coded

`engine/aligner.py` sets `verified=True` for every segment alignment. This explains why all 603 are verified (section 2E): the flag carries no information. Low-confidence results (0.285, 0.14) are therefore not distinguishable by it. Confidence is the only quality signal.

### 7.3 Still to diagnose (not yet investigated)

| Item | Status |
|---|---|
| Stray low-confidence segments inside long recordings (`305`, `273`, `228`) | Cause understood (min/max over all segments); handled by D20, no bug in matching itself. |
| Tied candidates on short fragments (`245`-`251`, `230(1)`, `262`) | Tie handling per D19; the matcher picks one candidate silently. Where the tie-break happens is not yet traced. |
| 16 pairs in `TEST` that are neither continuations nor retakes (R4) | Not investigated. May be partly explained by 7.1 (shrunken ranges distort my continuation test), so R4 should be re-measured after the range is corrected. |

## 8. Design evidence: how far chaining explains the editor (2026-11-10)

Measured on FINAL (unbroken; `TEST` is distorted because a middle section was cut and the clips after it moved). Ranges are from saved tracebacks (the corrected extent of section 7.1), not the stored shrunken ones. 132 recordings have a script-earlier predecessor.

| Start of a recording relative to the latest end among script-earlier clips | Count |
|---|---|
| within +-0.5 s (clean join) | 72 (55%) |
| earlier by more than 0.5 s (overlap with the previous clip) | 30 (23%) |
| later by 0.5-5 s | 8 (6%) |
| later by more than 5 s | 22 (17%) |

Chaining is therefore the dominant rule but not the whole story; the remaining 45% is editor judgment or a rule not yet understood (R4). **Correction (same day, after the user stated the alignment rule, D28):** the sentence that used to be here rejected word-based alignment of takes. That test used the *median over all shared words*, which was the wrong test. Testing the user's rule, aligning the clip's *first shared word* with the same word in another recording that covers it, reproduces the editor's relative position:

| | TEST | FINAL |
|---|---|---|
| Pairs sharing at least one matched script word | 71 | 173 |
| First shared word aligned: within 0.1 s / 0.5 s / 2 s | 51 / 54 / 62 | 107 / 128 / 140 |
| First shared word aligned: median error | 0.04 s | 0.05 s |
| Median over shared words (previous test): within 0.1 s / 0.5 s | 16 / 37 | 53 / 92 |

Speech versus file overlap, for pairs sharing no script word whose *files* overlap: speech overlaps in only 1 of 27 pairs (TEST) and 5 of 51 (FINAL). So where the editor overlaps files, it is almost always only silence (D28, second part).

Speech-to-speech gap between consecutive clips that share no word (silent tail of one plus silent head of the next): deciles 1.8-3.3 s up to the 60th percentile in TEST, median about 2.9 s; speech overlap in 0 of 65 (TEST) and 2 of 132 (FINAL). Only 1 of 65 (TEST) is under 1 s. So the editor mostly butt-joins files and leaves the natural silence, and overlaps silent edges only sometimes. The remaining 17-25% of joins with larger gaps (over 5 s) are not explained (R4).
