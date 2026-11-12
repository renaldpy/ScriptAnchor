# Design: chain timeline

Status: draft for user review (2026-11-10). No code is written until `docs/plan.md` is approved (D6).
Sources: `docs/decisions.md` (D1-D28), `docs/gap-analysis.md` (sections 6-8), `docs/architecture-map.md`.

## 1. Agreed understanding

**Goal.** Given a master script and many independent recordings by any speaker, build one multitrack audio timeline. Each recording is placed whole, in script order, following the editor's logic observed in `PROJECT_VOICELINES_TEST.drt` (and cross-checked on `PROJECT_VOICELINES_FINAL.drt`). The `.drt` files are sources of logic, not files to reproduce (D9, D27).

**Done means (D11).** Every recording is placed or listed as unknown. Script order holds. Takes of the same lines are stacked on separate tracks and aligned on a shared word. Continuations join in order. Nothing is cut.

**Hard constraints.** Whole files only (D1). No invented timing (D2). Existing `engine/` modules stay pure; new behaviour goes in new modules called from a new runner (D5). The October 23 output of `run_phase1.py` stays reproducible as a frozen reference (D3, D27).

**Said by the user, not assumed.** The time rule is D28: align a clip's first shared word with the same word in another covering recording; silent edges may overlap, spoken words of unrelated recordings may not. Joins butt-join files by default, with optional tightening.

**Assumed (to confirm in review).**
- The "first placed" recording is the alignment reference when several cover a word.
- The first script-ordered recording sits at 0 s.
- About 45% of joins in FINAL are not explained by this rule (R4). They are a known limitation, not a goal of this plan.

## 2. Architecture

```
Meta/Raw_Results, Data/*.pkl, transcripts, settings, [decisions file]
        │  (runner loads everything; engine modules do no I/O)
        ▼
 A. boundary fix            engine/boundry_refinment.py        (existing, fixed)
 B. recording evidence      engine/recording_evidence.py       (new, pure)
 C. relations + timeline    engine/chain_timeline.py           (new, pure)
 D. tracks                  engine/track_assignment.py         (existing, + optional order key)
 E. rule check + report     engine/timeline_rules.py, engine/chain_report.py   (new, pure)
 F. export                  engine/timeline_export.py, otio_export.py  (existing, + markers, fps, format options)
        ▼
 run_chain_timeline.py  → Exports/*.otio / *.xml, Meta/Debug/chain_report.txt
```

`run_phase1.py` and everything it calls keep their current behaviour. The only edits to existing files are listed in section 4.

## 3. New modules

### 3.1 `engine/recording_evidence.py` (gap B, D17-D20)

Turns one recording's segment matches into placement evidence.

- **Input:** the recording's segment alignments with their tracebacks (matched master words, confidence) and the master sentence ranges. Plain data in.
- **Output:** `RecordingEvidence(recording_file, status, region, ignored_segments, candidates, reason)`.
  - `status` is `placed` or `unknown`.
  - `region` is the dominant region's first and last master word and its anchored words.
  - `ignored_segments` are stray segments left out of placement, kept for the report.
  - `candidates` are tied positions, kept for the report.
- **Rules:**
  1. Group segments into regions that increase in script order. The best-supported region (matched words, then confidence) decides placement (D20).
  2. If no region clearly dominates, the status is `unknown` (D20).
  3. For a short fragment, prefer candidates that are a whole master sentence (D17), otherwise accept any match (D18). If candidates remain tied, the status is `unknown` with the tied candidates listed (D19).
  4. A decisions-file entry for the recording overrides the above (D25).
- **Thresholds** (what counts as "clearly dominates", "short fragment", "tied") are settings with named defaults, chosen in the plan from test fixtures, not hard-coded to `305`, `273` or `228`.
- **Depends on:** `utils.models` only.

### 3.2 `engine/chain_timeline.py` (gaps C and D, D12, D15, D16, D28)

Places every `placed` recording and builds the break list. Pure; inputs are `RecordingEvidence`, anchors (`Anchor.master_word`, `Anchor.recording_time`), each recording's file duration, speech start and end times, and recording-order keys. Outputs are clips (via `engine/audio_clip_planner.make_clip`), the list of unknown recordings, `TimelineBreak` records, and warnings.

Algorithm, in script order of each recording's dominant-region first word (ties by recording order):

1. **Root:** the first recording starts at 0.
2. **Shares a script word with an already-placed recording** (a take): choose the earliest placed such recording `A` and the first shared master word `w`. Set `B.start = A.start + A.time(w) - B.time(w)` (D28, part 1).
3. **Shares none** (a join): the predecessor is the placed recording whose script range ends latest before `B`'s first word.
   - Default (butt-join): `B.start` is the predecessor's file end. This is what the editor mostly did.
   - Tightening, if enabled with a minimum pause `p`: `B`'s first spoken word starts `p` seconds after the join PREDECESSOR's speech end (the predecessor only, not other placed recordings), and never later than the butt-join start: tightening only shortens the gap. Files may then overlap in silence only; the speech guard (step 4) still applies to every unrelated placed recording.
   - A recording placed by a person's position decision (D25) whose decided words hold none of its matched words has no anchor to align with: it is always joined this way by its decided script position (never a take, never the root), with a warning; with no predecessor it stays unknown.
4. **Speech guard (D28, part 2):** after placing, if `B`'s spoken words overlap the spoken words of a placed recording that shares no script word with it, move `B` to the earliest start without that overlap and add a warning. Takes of the same lines are exempt.
5. **Breaks (D13):** where a join skips master words (the next recording's first word is not adjacent to the predecessor's last), emit `TimelineBreak(timeline_time, first_missing_word, last_missing_word)`. No time is inserted for the gap (D12).
6. **Unknown recordings (D16):** placed after the last placed clip's end, on one extra track, back to back, with their reasons, tied candidates and (when their evidence pointed at words the chain could not use) that evidence span attached. A zero-length file stays in the report as unknown but is left out of the export.

Why this and not a global rate: it uses only relative evidence (shared words, file ends), so it cannot accumulate rate error and it works for any speaker.

### 3.3 `engine/timeline_rules.py` (D11, verification)

Scores any timeline on the five D11 rules and returns counts, not pass/fail:

| Rule | Check |
|---|---|
| Placed or listed | every input recording is a clip or an unknown entry |
| Script order | adjacent placed groups are in script order, except listed exceptions |
| Takes aligned | stacked takes' shared first word coincides within a tolerance |
| Joins | a join starts at the predecessor's end (or the tightened pause) |
| Whole files | every clip covers its full file, no source trimming |

It also reports unrelated-speech overlaps (D28). Run on the editor's `TEST` and FINAL timelines, it gives the reference scores the new output is compared with. It does not compare positions (D9).

### 3.4 `engine/chain_report.py`

Formats the review report (D25) from the outputs above: unknown recordings with reasons and tied candidates, ignored stray segments, warnings, breaks, "likely best take" flags (D15 option C, informational only), and, if a previous run is supplied, which recordings moved (D26). Returns text; the runner writes it.

## 4. Edits to existing files

Each is explicit, small and covered by a test written first.

| File | Change | Behaviour for existing callers |
|---|---|---|
| `engine/boundry_refinment.py` (gap A, A2) | Return the first and last MATCH step. Remove the digit-only "reliable word" gate that pins both boundaries to a digit. | **Changes stored ranges** for 155 of 603 segments, so a re-run of `run_phase1.py` may differ from October 23. I measure the exact difference first and show it to you for approval before this task is merged. |
| `engine/track_assignment.py` | Optional ordering key so takes starting together are ordered by recording order (D15), not by file-name text. | Default `None` keeps current behaviour exactly. |
| `engine/timeline_export.py`, `engine/otio_export.py` | Optional markers (D13), fps as a required explicit setting (D23), format selection. | Markers off by default; existing callers unchanged. |
| `run_phase1.py` | None, except the shared loaders move unchanged to `utils/phase1_inputs.py` and are imported back, so both runners use the same code. | Pure move, checked by the golden test. |

## 5. Runner and settings

`run_chain_timeline.py` loads the data, reads settings, calls the pure modules in order, and writes outputs. File creation times and the decisions file are read here and passed in as data (D15, D25).

| Setting | Default | Source |
|---|---|---|
| `--fps` | 24 | D23 |
| `--format` | `otio` (`xmeml`, `both`) | D23 |
| `--markers` | off | D23 |
| `--tighten-pause SECONDS` | off (butt-join) | user, this session |
| `--decisions FILE` | none | D25 |
| `--previous-run FILE` | none | D26 |

The decisions file is plain JSON: per recording, either `"unknown"` or a master word position. Anything else is rejected with a clear error at load time.

## 6. Data flow and errors

- Missing or corrupt inputs fail at load with the file named; nothing is silently skipped.
- A recording with no usable anchors is `unknown`, never guessed (D2), unless a person's position decision places it: then it is joined by that script position only, so no timing is invented.
- Every fallback leaves a trace in the report: warnings, ignored segments, tied candidates, moved clips.
- Determinism: no randomness and no clock reads inside the pure modules. Same inputs, settings and decisions file give the same output (D26).
- Re-runs recompute the whole timeline; expensive earlier steps remain cached by the existing resume-safe steps (D26).

## 7. Testing

Test-first, one task at a time. Real data used only where a fixture would be too large.

1. **Golden regression:** capture the current `run_phase1.py` output as a frozen reference; a test fails if the existing path changes (except the approved A2 difference).
2. **Unit tests per module:** boundary fix (digit and non-digit cases from segment 47), evidence (stray segment, tie, whole-sentence preference), chain timeline (take alignment, join, tightening, speech guard, break, unknown placement), tracks (order key), export (markers, fps).
3. **Invariants:** no unrelated speech overlap; every recording accounted for; whole files; determinism (run twice, compare).
4. **Editor comparison report:** `timeline_rules` on `TEST` and FINAL, then on the new output for the same recordings. Reported as numbers, not asserted as equality.

## 8. Known limits and out of scope

- About 45% of joins in FINAL are not explained by this rule (R4); expect differences from the editor there. `Timeline 1.drt` (R5) is not examined.
- Which of several covering recordings to align to is a simple first-placed rule; it can be refined with data later.
- Out of scope: cutting audio; speaker logic (D22); choosing between takes (D15); highlighting missing script text (D13); writing `.drt` files; deleting stale artifacts (`RECORDINGS/Master_Aligned_Audio.otio`, old `Data/*.pkl`), which are only listed for you to decide.
