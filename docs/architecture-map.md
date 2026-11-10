# Architecture map

Phase 0 deliverable. Built from the understand-anything knowledge graph (`.ua/knowledge-graph.json`, 147 files, 400 nodes, 587 edges), then checked against the source. Where the graph and the source disagree, the source wins. Facts below were read from code or measured from the artifacts, not assumed. Anything unverified is marked **(unverified)**.

Snapshot: branch `phase1-recording-duration`, HEAD `486b66f`, with a large uncommitted working tree (5 files deleted, 8 modified, 10 new). Several statements below describe the working tree, not HEAD.

## 1. Data flow, Raw_Results to track plan

```
RECORDINGS/*.m4a (134)
   | run_alignment.py (WhisperX transcribe + align, GPU)
   v
Meta/Raw_Results/*.json (134)        Output/Transcripts/*.txt (134)
   |
   |   Narration/master_script.txt
   |      | run_build_master_database -> pipeline/build_master_database.py
   |      v
   |   MasterDatabase  ->  Data/master_database.pkl   (+ Meta/master_database.json)
   |
   | run_build_segment_metadata -> pipeline/build_segment_metadata.py
   v
list[SegmentMetadata]  -> Data/segment_metadata.pkl   (603 segments)
   | run_build_segment_alignment -> pipeline/build_segment_alignment.py
   v
list[SegmentAlignment] -> Data/segment_alignments.pkl
list[Alignment]        -> Data/alignment_debug.pkl      (traceback per segment)
list[RecordingAlignment] -> Data/recording_alignments.pkl
   |
   |  run_phase1.py  (loads the 3 pickles + Raw_Results; reads durations via ffprobe)
   v
 [1] engine/recording_loader.load_all_recordings        -> list[Recording]
 [2] engine/recording_alignment_builder                 -> dict[file, RecordingAlignment]
     engine/recording_placement.collect_anchors         -> list[Anchor] per recording
     (bundled as)                                          RecordingInput
 [3] engine/phase1_timeline.build_phase1_timeline  (pure)
       engine/speaking_rate.measure_speaking_rate       -> SpeakingRate (one global words/s)
       engine/recording_placement.build_recording_placement -> RecordingPlacement | None
       engine/audio_clip_planner.make_placed_clip / make_unmatched_clips -> AudioClipPlan
       engine/track_assignment.assign_tracks            -> MultitrackTimelinePlan
     result: Phase1Timeline(speaking_rate, placements, unmatched, plan, warnings)
 [4] engine/recording_timeline_layout + engine/global_timeline  -> GlobalTimelineMap (diagnostic only)
 [5] engine/timeline_export.build_export_plan_result    -> ExportPlanResult / ExportTimeline (frames)
     engine/otio_export.build_otio_timeline_result      -> OtioBuildResult
     write_otio / write_xmeml                           -> Exports/*.otio, *_Premiere.xml
     Meta/Debug/phase1_report.txt
```

`run_all.py` runs only the three build scripts (master database, segment metadata, segment alignment). Transcription (`run_alignment.py`) and `run_phase1.py` are run by hand.

## 2. Modules by step

Pure = no I/O. I read `recording_placement`, `speaking_rate`, `audio_clip_planner`, `track_assignment`, `phase1_timeline`, `recording_alignment_builder` in full and they do no file access. For `timeline_export`, `global_timeline`, `recording_timeline_layout` the "pure" label comes from their docstrings and imports **(unverified in full)**.

### Step 0, transcription
| Module | Responsibility | In / Out |
|---|---|---|
| `run_alignment.py` | WhisperX transcribe + word-align per recording, GPU memory logging, retry, error log | `RECORDINGS/*.m4a` -> `Meta/Raw_Results/*.json`, `Output/Transcripts/*.txt`, `Meta/errors.log` |

### Step 1, master database
| Module | Responsibility |
|---|---|
| `pipeline/build_master_database.py` | Canonicalise the script, build vocabulary, n-gram index, IDF, sentence ranges -> `MasterDatabase` |
| `engine/canonicalizer.py`, `utils/canonical_pipeline.py`, `utils/normalize.py`, `engine/number_normalizer.py`, `engine/currency_expand.py`, `engine/contractions.py`, `engine/token_expanders.py`, `engine/lemmatizer.py`, `utils/USUK_text_normalizer.py` | Text normalisation. Each token keeps a mapping back to its raw index (`canonical_mapping`). |
| `engine/build_idf.py`, `utils/ngrams.py`, `utils/scoring.py`, `utils/choose_ngram.py`, `engine/phrase_dictionary.py`, `engine/entity_recognizer.py`, `engine/sentence_window.py` | Index and scoring helpers |

### Step 2, segment metadata
| Module | Responsibility |
|---|---|
| `pipeline/build_segment_metadata.py` | Raw WhisperX segments -> `SegmentMetadata` (canonical words, ids, unknown words), applies stored transcript corrections |
| `engine/segment_builder.py`, `engine/apply_transcript_corrections.py`, `engine/transcript_collection_storage.py`, `engine/collect_unknown_phrases.py`, `engine/rebuild_corrected_segments.py` | Segment build and correction support |
| `pipeline/review_corrections.py` | Interactive human review of unknown phrases (run by `run_review_correction.py`). This is the one existing human-in-the-loop step. |

### Step 3, segment alignment (segment against whole master script)
| Module | Responsibility |
|---|---|
| `pipeline/build_segment_alignment.py` | Drive per-segment alignment, write the three alignment pickles |
| `engine/candidate_generator.py` -> `candidate_scoring.py` -> `verifier.py` / `long_segment_verifier.py` -> `aligner.py` | Candidate positions by n-gram voting, then edlib alignment in a window, then verification |
| `engine/edlib_alignment.py`, `edlib_traceback.py`, `best_window_candidate.py`, `window.py`, `sliding_window.py`, `long_segment_*.py`, `boundary_estimator.py`, `boundry_refinment.py`, `repair.py`, `fuzzy_matcher.py`, `anchors.py`, `confidence.py`, `scorer.py`, `alignment_statistics.py`, `local_aligner.py` | Alignment internals. `anchors.py` extracts numeric/entity anchor runs used to raise confidence. |
| `engine/recording_alignment_builder.py` | `SegmentAlignment`s -> one coarse `RecordingAlignment` per recording (first_word, last_word, mean confidence, coverage). Warns on out-of-order segments but does not store it. |
| `pipeline/build_recording_segment_alignments.py` + `engine/recording_segment_alignment_builder.py` | Per-recording per-segment view. **Not wired into `run_all` or `run_phase1`; no output in `Data/`.** |

### Phase 1, placement and export
| Module | Public functions | Pure? | Granularity |
|---|---|---|---|
| `engine/recording_loader.py` | `load_recording(s)` | No (reads JSON, ffprobe) | Whole recording |
| `engine/recording_placement.py` | `collect_anchors`, `estimate_placement`, `build_recording_placement`, `word_drift_seconds` | Yes | **Whole recording**, from segment anchors |
| `engine/speaking_rate.py` | `measure_recording_rate`, `measure_speaking_rate` | Yes | Whole-corpus rate |
| `engine/audio_clip_planner.py` | `make_clip`, `make_placed_clip`, `make_unmatched_clips`, `origin_shift`, `shift_placement_to_origin` | Yes | Whole recording, source always `[0, duration]` |
| `engine/track_assignment.py` | `assign_tracks` | Yes | Whole recording |
| `engine/phase1_timeline.py` | `build_phase1_timeline` | Yes | Whole recording |
| `engine/timeline_export.py` | `build_export_plan(_result)`, `seconds_to_frame` | Yes | Whole recording |
| `engine/otio_export.py` | `build_otio_timeline(_result)`, `write_otio`, `write_xmeml` | No (writes files) | Whole recording |
| `engine/recording_timeline_layout.py`, `engine/global_timeline.py` | `build_all_recording_timeline_layouts`, `build_global_timeline` | Yes | **Segment-level** (see section 5) |
| `engine/master_timing.py` | NW-align a reference narration to the script | Yes | Needs a reference narration (see section 5) |
| `run_phase1.py` | `validate_inputs`, `_build_inputs`, `_write_report`, `run` | No | Runner |

## 3. Persisted artifacts

| Artifact | Writer | Reader | Contents | State |
|---|---|---|---|---|
| `Meta/Raw_Results/*.json` (134) | `run_alignment.py` | `recording_loader`, `build_segment_metadata` | WhisperX segments + word timings per recording | Live |
| `Output/Transcripts/*.txt` (134) | `run_alignment.py` | `utils/io.transcript_path` (path only) | Plain transcript text, attached to clips as `transcript_file` | Live. Gitignored. |
| `Narration/master_script.txt` | Human | `build_master_database` | Master script, 2,880 whitespace words, 2,930 canonical tokens | Input |
| `Data/master_database.pkl` (+ `Meta/master_database.json`) | `build_master_database` | Steps 2, 3 | `MasterDatabase` | Live. `Data/master_database.json` is a 0-byte stray. |
| `Data/segment_metadata.pkl` (+ `.json`) | `build_segment_metadata` | Step 3, `run_phase1` | `SegmentMetadata` x 603 | Live |
| `Data/segment_alignments.pkl` (+ `.json`) | `build_segment_alignment` | `run_phase1`, review | `SegmentAlignment` x 603. All 603 are `verified=True`. | Live |
| `Data/alignment_debug.pkl` (+ `.json`) | `build_segment_alignment` | `run_phase1` (`collect_anchors`) | `Alignment` with word-level traceback | Live |
| `Data/recording_alignments.pkl` (+ `.json`) | `build_segment_alignment` | Not read by `run_phase1` (it rebuilds them in memory) | `RecordingAlignment` x 134 | Written, then recomputed |
| `Data/transcript_corrections.pkl` | review tool | Step 2 | Phrase corrections | **Not present** in `Data/` |
| `Data/recording_segment_alignments.pkl` | `build_recording_segment_alignments` | none | Per-segment view | **Never produced** |
| `Exports/Master_Aligned_Audio.otio`, `*_Premiere.xml` | `run_phase1` | Resolve / Premiere | 134 clips, 10 tracks, 25 fps (placeholder) | Live (2026-10-23) |
| `Meta/Debug/phase1_report.txt` | `run_phase1` | Human | Rate, placements, tracks | Live (2026-10-23) |
| `Data/timeline_plan.pkl`, `timeline_track_plan.pkl`, `global_timeline_map.pkl`, `recording_timeline_layouts.pkl`, `audio_clip_plan_results.pkl`, `resolve_export_plan.pkl` (+ `Meta/*.json`) | Deleted scripts (`build_timeline_export`, `build_track_assignment`, ...) | Nobody | Old segment-era pipeline output (2026-09-30, 30 fps, 8 tracks) | **Stale. Do not trust.** |
| `Meta/Debug/timeline_decisions*.{json,txt}`, `phase1_summary.json` | Deleted Step 6 | Nobody | Old primary/alternate decisions (153 selections, 151 conflicts) | **Stale** |

## 4. Model types passed between steps (`utils/models.py`)

`MasterDatabase` -> `SegmentMetadata` -> `Candidate`/`Evidence` -> `Alignment` (with `TracebackStep`, `AnchorMatch`, `AlignmentStatistics`) -> `SegmentAlignment` -> `RecordingAlignment`.
In parallel: raw JSON -> `RecordingWord` -> `RecordingSegment` -> `Recording` (carries ffprobe `duration`).
Phase 1: `Anchor` (in `recording_placement.py`) -> `RecordingPlacement` -> `AudioClipPlan` -> `TimelineTrackPlan` -> `MultitrackTimelinePlan` -> `ExportClip`/`ExportTrack`/`ExportTimeline` -> OTIO.
Dataclasses in `phase1_timeline.py` and `speaking_rate.py` (`RecordingInput`, `Phase1Timeline`, `SpeakingRate`) are frozen. The `models.py` ones mostly are not.

## 5. Segment-designed vs whole-recording-designed (constraint 1)

| Item | Designed around | Verdict |
|---|---|---|
| `recording_placement`, `audio_clip_planner`, `track_assignment`, `phase1_timeline`, `timeline_export`, `otio_export` | Whole recording | OK. Source range is always `[0, duration]`. Nothing slices audio. |
| `Anchor`s from `collect_anchors` | Segments as **evidence only** | OK, this is the intended use |
| `TimelineSegment`, `RecordingTimelineLayout`, `GlobalTimelineMap`, `TimelineConflict`, `build_global_timeline` | Segment clips projected onto the timeline | **Mismatch.** Still called from `run_phase1.py`. The notes say it only feeds a diagnostic, but `GlobalTimelineMap` and layouts are segment-granular. Candidate for removal or rewrite at whole-recording level. |
| `TimelineDecisionRegion`, `TimelineSelection`, `EditorialTimeline` | Regions of the timeline with winner/alternate | **Mismatch and dead.** The types remain in `models.py`, but `engine/editorial_timeline.py` is deleted. `models.py` still imports it in a comment. No winner/alternate logic exists today. |
| `AudioClipPlan.segment_ids`, `ExportClip.segment_ids` | Segment provenance | Always `[]` now. Harmless but misleading. |
| `RecordingAlignment.first_word/last_word` | Single contiguous extent | **Wrong for multi-region recordings** (see weak points). |
| `engine/master_timing.py` | A full reference narration | **Conflicts with constraint 3.** Only `debug/debug_recording_placement.py` imports it. |
| `TimelineExportSettings.fps` / `TIMELINE_FPS = 25.0` | Placeholder | The `.drt` is 24 fps. Open question. |

## 6. Known weak points

1. **What defines time is a single global words-per-second constant.** `measure_speaking_rate` takes the median of per-recording least-squares slopes, 2.1308 w/s from 98 of 134 recordings. 36 recordings had too few anchors or span to contribute. Every placement converts `master_word * (1/rate) - recording_time`. Recordings that read faster or slower than the median drift (report: median drift 0.88 s, p90 2.68 s, max 67.28 s for `273`). This is the "master-timeline reference choice" and it is exactly the open question in constraint 3.
2. **Offset uses only the first 3 anchors in script order** (`OPENING_ANCHOR_COUNT = 3`). For a recording whose segments are not in script order, the lowest-numbered master words are not the first words spoken, so the offset is wrong. The out-of-order warnings fired for `228`, `229`, `236(1)`, `273`, `305` when I re-ran it.
3. **Unplaceable recordings are almost impossible.** A recording is unmatched only if it has no `RecordingAlignment` or zero anchors. Currently 0 of 134 are. A recording with 1 anchor is placed from 1 point. 20 recordings have fewer than 10 anchors.
4. **Step 6 is unresolved.** With `editorial_timeline.py` gone, nothing decides between overlapping takes. `assign_tracks` puts every recording on the lowest free track, so retakes pile onto separate tracks (10 tracks, sizes 43/36/25/16/4/2/2/2/2/2). No "winner" concept. This was intended ("No recording is ranked above another") but it means takes of the same line are all present.
5. **All 603 segment alignments are `verified=True`**, so `is_usable_segment_alignment` filters nothing. Whether failures are dropped upstream or the verifier never rejects is **(unverified)**.
6. **Reproducibility is untracked.** The working tree has changed since the last exports. I re-ran the current code in memory (no writes) and it reproduces the Oct 23 report: rate 2.1308 w/s, 134 placed, 0 unmatched, 10 tracks. So the exports in `Exports/` are current for this code, but nothing is committed.
7. **The provided `.drt` does not come from this pipeline's current output** (see `gap-analysis.md`).
