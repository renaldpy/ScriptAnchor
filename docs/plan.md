# Chain Timeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax. Pause for user review after every task (brief, Phase 5). Commit only after that review.

**Goal:** Build a second, rule-based timeline path that places whole recordings in script order by aligning shared words, with takes stacked, joins butt-joined, unknowns last, and a review report. The existing path keeps working.

**Architecture:** Pure modules `recording_evidence` (what each recording says about its place), `chain_timeline` (placement), `timeline_rules` (scoring), `chain_report` (text). A new runner does all I/O. Existing `engine/` modules get four small, test-first edits (design section 4).

**Tech Stack:** Python (use `.venv/Scripts/python.exe`), pytest, frozen dataclasses with type annotations, `opentimelineio`. Run tests from `D:\whisperX`: `.venv/Scripts/python.exe -m pytest <path> -v`.

**Spec:** `docs/design.md` (decisions in `docs/decisions.md`, D1-D29; evidence in `docs/gap-analysis.md`).

## Global Constraints

- Atomic unit is a whole recording file; nothing is sliced (`source_start=0`, `source_end=duration`) (D1).
- No fabricated timing: a position without evidence stays unknown (D2).
- `engine/` modules are pure (no file, network or clock access); new behaviour goes in new modules called from a runner (D5).
- Time comes only from shared-word alignment and file ends; no global words-per-second rate (D12, D28).
- Spoken words of recordings that share no script word never overlap; silent file edges may (D28).
- Unknown recordings go after the last placed clip, on one extra track, back to back (D16).
- Defaults: fps 24, format `otio`, markers off, tightening off (D23, D29).
- Thresholds are named settings with defaults, never hard-coded to `305`, `273`, `228` (design 3.1).
- No code merged before this plan is approved (D6); the October 23 output of `run_phase1.py` stays reproducible except the A2 difference the user approves (D3, D27).

## Review Focus

- Alignment puts a take before the earliest recording, giving a negative start: the whole timeline shifts to origin (Task 5).
- A recording has no anchors, or zero speech words, or zero duration: it becomes unknown, never an exception or a guess (Tasks 3, 5).
- Two recordings with identical anchors and start: both stay, ordered by recording order, no division by zero (Task 5, 9).
- A decisions-file entry names a recording that does not exist, or has a bad shape: rejected at load with the entry named (Task 4).
- Alignment reference graph: A aligned to B and B to A must not loop; reference is always an earlier-placed recording (Task 5).
- An empty recording list or all-unknown input produces an empty, valid timeline and report (Task 12).
- Re-run with identical inputs gives byte-identical output (Task 12).
- fps zero, negative or missing is rejected, never defaulted silently (Task 10).

## File Structure

| File | Role |
|---|---|
| `engine/boundry_refinment.py` | modify: first/last MATCH (Task 1) |
| `engine/recording_evidence.py` | new: evidence, regions, fragments (Tasks 2, 3) |
| `utils/decisions_file.py` | new: load/validate decisions JSON (Task 4) |
| `engine/chain_timeline.py` | new: placement (Tasks 5-8) |
| `engine/track_assignment.py` | modify: optional order key (Task 9) |
| `utils/drt_reader.py`, `engine/timeline_rules.py` | new: editor files and scoring (Tasks 10, 11) |
| `engine/timeline_export.py`, `engine/otio_export.py` | modify: markers, fps, format (Task 12) |
| `engine/chain_report.py` | new: report text (Task 13) |
| `utils/phase1_inputs.py`, `run_chain_timeline.py` | new: shared loaders, runner (Tasks 14, 15) |
| `docs/evaluation.md` | new: results (Task 16) |

**Before Task 0:** the working tree has large uncommitted changes that are not part of this plan. Ask the user whether to commit or branch them first, so the baseline and later diffs are clean.

---

### Task 0: Regression harness (frozen current output)

**Files:** Create `tools/capture_phase1_baseline.py`, `tests/golden/phase1_baseline.json`, `tests/test_phase1_golden.py`.

**Interfaces:**
- Produces: `run_phase1_in_memory() -> list[dict]` in the tool (one dict per clip: `recording`, `track`, `start`, `end`), reusing the in-memory re-run already proven to equal the Oct 23 report (rate 2.1308, 134 placed, 10 tracks).

- [ ] **Step 1: Write failing test** `test_current_phase1_output_matches_baseline`: loads the baseline JSON, runs the in-memory pipeline, asserts equal clip lists (starts to 3 decimals). Skips with a clear message if `Data/*.pkl` or `Meta/Raw_Results` are missing.
- [ ] **Step 2: Run it.** Expected: FAIL (baseline file missing).
- [ ] **Step 3: Implement** the capture tool: calls the same functions as `run_phase1.run` up to `build_phase1_timeline`, writes the JSON. Run it once.
- [ ] **Step 4: Run the test.** Expected: PASS, and the JSON has 134 clips on 10 tracks ending 1,376.5 s.
- [ ] **Step 5: Commit** after user review.

### Task 1: Boundary fix (gap A, A2)

**Files:** Modify `engine/boundry_refinment.py`; create `tests/test_boundary_refinement.py`.

**Interfaces:** Consumes `refine_boundary(alignment, segment, database) -> tuple[int, int]` (unchanged signature).

- [ ] **Step 1: Write failing tests** (build `Alignment` objects with `TracebackStep`s): `test_digit_in_segment_does_not_pin_boundaries` (17 MATCH steps at 1124-1140, a digit at 1129 → `(1124, 1140)`); `test_no_digit_returns_first_and_last_match`; `test_no_matches_returns_anchor_twice`.
- [ ] **Step 2: Run.** Expected: first test FAILS with `(1129, 1129)`.
- [ ] **Step 3: Implement:** return the first and last MATCH master indices; delete the dead word-score loops.
- [ ] **Step 4: Run tests.** Expected: PASS; `test_phase1_golden` still PASS (pickles unchanged).
- [ ] **Step 5: Measure the effect, then STOP for approval.** Copy `Data/` to a scratch directory (never overwrite `Data/`), rebuild segment alignments there with the fixed code (check how `run_build_segment_alignment.py` takes paths; if it cannot write elsewhere, run it with the scratch copy as the working directory), re-run Phase 1 in memory, and write `docs/a2-effect.md`: word coverage before/after (expected 74.6% → about 98.7%) and the placement differences from the baseline. Show the user. Merge only on approval (D29).
- [ ] **Step 6: Commit** after approval.

### Task 2: Recording evidence, regions (gap B, D20)

**Files:** Create `engine/recording_evidence.py`, `tests/test_recording_evidence.py`.

**Interfaces:**
- Produces: frozen dataclasses `CandidateSpan(first_word:int, last_word:int, score:float)`, `SegmentEvidence(segment_id:int, matched_words:tuple[int,...], confidence:float, candidates:tuple[CandidateSpan,...])`, `EvidenceSettings(min_dominance:float=..., short_fragment_words:int=...)` (defaults chosen from fixtures), `RecordingEvidence(recording_file:str, status:str, first_word:int|None, last_word:int|None, anchored_words:tuple[int,...], ignored_segments:tuple[int,...], candidates:tuple[CandidateSpan,...], reason:str)`, and `build_evidence(recording_file, segments, sentence_ranges, settings, override=None) -> RecordingEvidence`. `status` is `"placed"` or `"unknown"`.

- [ ] **Step 1: Write failing tests:** `test_stray_segment_ignored_main_region_decides` (seven segments at words 2871-2929 conf 1.0 plus one at 2005-2006 conf 0.285 → `first_word=2871`, `ignored_segments=(stray id,)`); `test_no_dominant_region_is_unknown` (two equal regions); `test_recording_without_matches_is_unknown`.
- [ ] **Step 2: Run.** Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `build_evidence`: group segments into script-increasing regions; the region with most matched words, then highest mean confidence, wins if its share of matched words meets `min_dominance`; otherwise `unknown`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 3: Fragments and ties (D17-D19)

**Files:** Modify `engine/recording_evidence.py`, `tests/test_recording_evidence.py`.

**Interfaces:** Consumes Task 2 types. `sentence_ranges` is the master database's list of `(first_word, last_word)`.

- [ ] **Step 1: Write failing tests:** `test_fragment_prefers_whole_sentence_candidate` (four tied candidates, one equals a full sentence range → placed there, `reason` mentions whole sentence); `test_tied_fragment_without_whole_sentence_is_unknown_with_candidates` (all tied, none whole → `unknown`, `candidates` listed); `test_fragment_with_single_best_candidate_is_placed`; `test_full_sentence_recording_not_treated_as_fragment` (17-word segment stays a normal placement).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the fragment branch: applies when the recording's matched words ≤ `short_fragment_words`; prefer whole-sentence candidates, else the single top-scoring candidate, else `unknown` with tied candidates.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 4: Decisions file (D25)

**Files:** Create `utils/decisions_file.py`, `tests/test_decisions_file.py`. Modify `engine/recording_evidence.py` to honour `override`.

**Interfaces:** Produces `load_decisions(path, known_recordings:set[str]) -> dict[str, Decision]` with `Decision(kind:"unknown"|"position", first_word:int|None)`. `build_evidence(..., override=Decision|None)`.

- [ ] **Step 1: Write failing tests:** `test_valid_file_loads`; `test_unknown_recording_name_rejected_naming_the_entry`; `test_bad_shape_rejected`; `test_override_position_places_recording`; `test_override_unknown_forces_unknown`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the loader (plain JSON, explicit validation, clear `ValueError`s) and the override branch.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 5: Placement, roots and take alignment (D28 part 1)

**Files:** Create `engine/chain_timeline.py`, `tests/test_chain_timeline.py`.

**Interfaces:**
- Consumes: `Anchor(master_word, recording_time, weight)` from `engine/recording_placement.py`; `RecordingEvidence`; `engine/audio_clip_planner.make_clip`.
- Produces: `ChainInput(evidence, anchors:tuple[Anchor,...], duration:float, speech_start:float, speech_end:float, order_key:float, transcript_file:str)`, `ChainSettings(tighten_pause:float|None=None)`, `ChainResult(clips:tuple[AudioClipPlan,...], unknown_clips:tuple[AudioClipPlan,...], breaks:tuple[TimelineBreak,...], warnings:tuple[str,...])`, `build_chain_timeline(inputs, settings) -> ChainResult`.

- [ ] **Step 1: Write failing tests:** `test_first_recording_starts_at_zero`; `test_take_aligned_on_first_shared_word` (A anchors `{10:1.0, 11:1.5}` at start 0; B anchors `{10:0.4, 11:0.9}` → B starts 0.6); `test_alignment_reference_is_earliest_placed_recording`; `test_negative_start_shifts_timeline_to_origin` (B's shared word earlier than A's → everything shifted so the minimum start is 0, relative offsets kept); `test_recording_without_anchors_is_unknown_not_error`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** ordering (dominant first word, then `order_key`), root, take alignment against the earliest placed sharer using that sharer's first shared word, shift to origin via `audio_clip_planner.shift_placement_to_origin` semantics.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 6: Joins and breaks (D12, D13)

**Files:** Modify `engine/chain_timeline.py`, `tests/test_chain_timeline.py`.

**Interfaces:** Produces `TimelineBreak(timeline_time:float, first_missing_word:int, last_missing_word:int)`.

- [ ] **Step 1: Write failing tests:** `test_join_starts_at_predecessor_file_end`; `test_predecessor_is_recording_whose_range_ends_latest_before`; `test_skipped_master_words_emit_break_with_range`; `test_skipped_words_add_no_timeline_time` (a 1,213-word skip changes nothing about the start); `test_adjacent_words_emit_no_break`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** joins and break emission.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 7: Tightening and speech guard (D28 part 2)

**Files:** Modify `engine/chain_timeline.py`, `tests/test_chain_timeline.py`.

**Interfaces:** `ChainSettings.tighten_pause` (None = butt-join).

- [ ] **Step 1: Write failing tests:** `test_default_does_not_overlap_files`; `test_tighten_overlaps_only_silent_edges` (with `tighten_pause=0.5`, B's first spoken word starts 0.5 s after A's last; files overlap; no speech overlap); `test_unrelated_speech_never_overlaps_after_placement` (alignment forces overlap → B moved later and a warning added); `test_takes_of_same_lines_are_exempt_from_speech_guard`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** tightening and the guard.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 8: Unknown recordings last (D16)

**Files:** Modify `engine/chain_timeline.py`, `tests/test_chain_timeline.py`.

- [ ] **Step 1: Write failing tests:** `test_unknown_start_after_last_placed_end`; `test_unknown_are_back_to_back_in_recording_order`; `test_unknown_keep_reason_and_candidates`; `test_all_unknown_input_starts_at_zero`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with `make_clip(..., reason="unknown")`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 9: Track order key (D15)

**Files:** Modify `engine/track_assignment.py`; extend `tests/test_track_assignment.py`.

**Interfaces:** `assign_tracks(placed, unmatched=(), order_key: Callable[[AudioClipPlan], object] | None = None)`.

- [ ] **Step 1: Write failing tests:** `test_default_order_unchanged` (existing behaviour); `test_equal_start_takes_ordered_by_key`; `test_unmatched_still_on_one_extra_track`.
- [ ] **Step 2: Run.** Expected: key tests FAIL.
- [ ] **Step 3: Implement** the optional key as the tie-break after start time.
- [ ] **Step 4: Run all of `tests/`.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 10: Reading the editor's files

**Files:** Create `utils/drt_reader.py`, `tests/test_drt_reader.py`.

**Interfaces:** Produces `read_drt_clips(path) -> list[EditorClip]` with `EditorClip(recording_file, track, start_seconds, duration_seconds)` (24 fps, origin 01:00:00:00; `frame|hex` values use the leading integer). Parsing is read-only.

- [ ] **Step 1: Write failing tests** with a tiny zip built in the test: `test_reads_name_track_start_duration`; `test_frame_pipe_hex_uses_leading_integer`; `test_bad_zip_rejected_with_path`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with the standard `zipfile` and regex/XML parsing (extract into a fresh directory only; never run anything from the archive).
- [ ] **Step 4: Run.** Expected: PASS; a separate manual check reads `PROJECT_VOICELINES_TEST.drt` as 67 clips and FINAL as 134.
- [ ] **Step 5: Commit** after review.

### Task 11: Rule scoring (D11)

**Files:** Create `engine/timeline_rules.py`, `tests/test_timeline_rules.py`.

**Interfaces:** Produces `RuleScores(placed_or_listed:int, script_order_breaks:int, takes_aligned:int, takes_total:int, joins_on_time:int, joins_total:int, whole_files:bool, unrelated_speech_overlaps:int)` and `score_timeline(clips, evidence_by_recording, anchors_by_recording, speech_by_recording, all_recordings) -> RuleScores`.

- [ ] **Step 1: Write failing tests:** one per rule on a hand-built timeline, e.g. `test_counts_script_order_break`, `test_takes_aligned_within_tolerance`, `test_unrelated_speech_overlap_counted`, `test_missing_recording_counted_as_unaccounted`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** counts only (no pass/fail), tolerance a named setting.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 12: Export options (D13, D23)

**Files:** Modify `engine/timeline_export.py`, `engine/otio_export.py`; create `tests/test_export_options.py`.

**Interfaces:** `TimelineExportSettings.fps` stays required and is validated (> 0). New optional `markers: Sequence[TimelineBreak]=()`; `write_outputs(result, format: Literal["otio","xmeml","both"], ...)` in the runner layer.

- [ ] **Step 1: Write failing tests:** `test_fps_zero_or_negative_rejected`; `test_markers_written_at_break_times_with_missing_range_in_name`; `test_no_markers_by_default`; `test_unknown_track_named_unused`; `test_clip_metadata_has_reason_candidates_and_best_take_flag`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** optional markers (OTIO `Marker` on the timeline), validation, track name for the unknown track, extra metadata.
- [ ] **Step 4: Run all `tests/`.** Expected: PASS, including `test_export_writers.py` and the golden test.
- [ ] **Step 5: Commit** after review.

### Task 13: Review report (D25, D26)

**Files:** Create `engine/chain_report.py`, `tests/test_chain_report.py`.

**Interfaces:** `format_report(result: ChainResult, evidence: Sequence[RecordingEvidence], previous_starts: Mapping[str,float] | None) -> str`; `likely_best_take(result: ChainResult, evidence: Sequence[RecordingEvidence]) -> dict[str, bool]` (informational flag, D15 option C: within each group of stacked takes, the take with the highest evidence confidence; moves and removes nothing).

- [ ] **Step 1: Write failing tests:** `test_lists_unknown_with_reason_and_tied_candidates`; `test_lists_ignored_stray_segments`; `test_lists_breaks_and_warnings`; `test_moved_recordings_only_when_previous_given`; `test_likely_best_take_flags_one_per_group_and_changes_no_clip`; `test_empty_input_gives_valid_report`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** text formatting (no I/O).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 14: Shared loaders

**Files:** Create `utils/phase1_inputs.py`; modify `run_phase1.py` to import them.

**Interfaces:** Moves `_load_by_id`, `_build_inputs` and the path constants unchanged and exposes them under public names.

- [ ] **Step 1: Confirm** `test_phase1_golden` passes now.
- [ ] **Step 2: Move** the functions; leave behaviour identical.
- [ ] **Step 3: Run the golden test and all of `tests/`.** Expected: PASS (a pure move changes nothing).
- [ ] **Step 4: Commit** after review.

### Task 15: Runner

**Files:** Create `run_chain_timeline.py`, `tests/test_chain_runner.py`.

**Interfaces:** CLI options per design section 5 (`--fps`, `--format`, `--markers`, `--tighten-pause`, `--decisions`, `--previous-run`). Writes `Exports/Chain_Aligned_Audio.otio` (and xmeml per `--format`), `Meta/Debug/chain_report.txt` and `Meta/Debug/chain_starts.json` (recording → start seconds, which `--previous-run` reads); never writes `Exports/Master_Aligned_Audio*`.

- [ ] **Step 1: Write failing tests** (real data, skipped if inputs absent): `test_every_recording_is_clip_or_listed_unknown`; `test_runs_twice_identical_output`; `test_previous_run_file_round_trips`; `test_whole_files_only`; `test_does_not_touch_phase1_outputs`; `test_bad_decisions_file_fails_before_writing`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the runner: load, build `SegmentEvidence` from tracebacks and `top_candidates`, build evidence, run `build_chain_timeline`, `assign_tracks` with the order key (file creation time, then name), export, report.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** after review.

### Task 16: Evaluation against the editor

**Files:** Create `tools/evaluate_against_editor.py`, `docs/evaluation.md`.

- [ ] **Step 1: Write failing test** `test_rule_scores_for_test_and_final_files` asserting the tool returns a `RuleScores` for each `.drt` and for the new output.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the tool: scores `TEST`, FINAL and the new output on the same five rules; write `docs/evaluation.md` with numbers and the list of differences. No pass/fail on positions (D9).
- [ ] **Step 4: Run.** Expected: PASS; user reviews `docs/evaluation.md`, including the R4 limit.
- [ ] **Step 5: Commit** after review.
