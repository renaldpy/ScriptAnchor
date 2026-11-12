# Alignment Pipeline — "Where does this take belong on the master script?"

**Built on [WhisperX](https://github.com/m-bain/whisperx) · GPU + Hugging Face token required · pure Python, no external service beyond WhisperX/HF**

> This repo is a personal extension layered on top of the [WhisperX](https://github.com/m-bain/whisperx)
> transcription engine — everything below is this project's own alignment/timeline pipeline.
> For WhisperX itself (installation, model options, the base transcription/diarization CLI),
> see the [upstream WhisperX project](https://github.com/m-bain/whisperx).

A folder of raw recordings, read out of order, with retakes and ad-libs, against one
reference master script — this pipeline finds **where in the script each recording
belongs**, decides which take is the primary and which are alternates, places every
recording on a real-time multitrack timeline, and exports a `.otio` file that drops
straight into DaVinci Resolve.

Nobody transcribes the master script by hand. Nobody scrubs hours of audio hunting for
the take that matches line 340. That's what this replaces.

```
RECORDINGS/*.m4a ──▶ WhisperX transcription + diarization ──▶ Meta/Raw_Results/*.json
Narration/master_script.txt ──▶ vocabulary + n-gram index ──▶ Data/master_database.pkl
                                          │
                                          ▼
                    candidate generation → verification → boundary refinement
                                          │
                                          ▼
                global timeline placement (primary take vs. alternates, nothing dropped)
                                          │
                                          ▼
                              Exports/Master_Aligned_Audio.otio
```

> The problem: a recording's Whisper segments tell you roughly what was said and when
> *in that file* — never where it sits in the master script, and never which of several
> overlapping takes is the one worth cutting in. Matching that by ear does not scale
> past a handful of recordings.

## What it does

| Stage | What happens |
|---|---|
| **Transcribe + diarize** | `run_alignment.py` runs WhisperX + speaker diarization over every file in `RECORDINGS/`, writes one JSON per recording to `Meta/Raw_Results/`. Retries per file (`MAX_RETRIES = 3`), logs failures to `Meta/errors.log` instead of aborting the batch. |
| **Index the master script** | `pipeline/build_master_database.py` canonicalizes `Narration/master_script.txt` and builds a vocabulary (each word → integer ID, sorted by frequency), a 1/2/3-gram search index, sentence boundaries, and a real per-word IDF table (`log(N / frequency)`) — not a placeholder. |
| **Candidate generation** | `engine/candidate_generator.py` n-gram-votes every transcript segment against the index (3-gram → 2-gram → 1-gram → fuzzy-match fallback), returning a ranked list of candidate master-script positions per segment, each with its supporting evidence. |
| **Verification** | `engine/verifier.py` actually aligns each candidate against a master-script window using Edlib edit-distance alignment — voting finds *where to look*, this confirms *it matches*. Long segments get their own evaluator/verifier pair (`long_segment_evaluator.py`, `long_segment_verifier.py`) sized to the segment instead of fixed sentence windows. |
| **Boundary refinement** | `engine/boundry_refinment.py` walks in from both ends of a verified match and locks the boundary at the first/last *informative* word, so a segment's edges don't bleed into unrelated, adjacent script text. |
| **Text normalization** | Numbers, currency, contractions and spelling variants are canonicalized on both sides before matching — see below. Without this, `"$135B"` in a transcript and `"one hundred thirty-five billion dollars"` in the script never n-gram-match. |
| **Whole-recording placement** | `engine/recording_placement.py` places the *entire* recording file — never a cut-down segment — using word-level timing anchors from the alignment traceback, never a Whisper segment's start-time (verified unreliable; see the module's own postmortem docstring). |
| **Primary / alternate resolution** | When recordings genuinely overlap on the same part of the script, the best one becomes primary (track 0); the rest become alternates on separate tracks, aligned to the same position. Nothing is discarded — every take survives into the export. |
| **Interactive correction review** | `pipeline/review_corrections.py` is a terminal tool: groups unfamiliar transcript phrases by frequency, shows master-script context, lets you approve one canonical correction that gets applied everywhere that phrase occurs. |
| **OTIO export** | `engine/otio_export.py` writes `Exports/Master_Aligned_Audio.otio` — references source recordings in place (doesn't duplicate media), replaces a clip with a same-duration gap (and logs it) if its source file is missing, rather than breaking the timeline. |

## Try it

### Requirements

- A CUDA GPU. `device = "cuda"` is hardcoded in `run_alignment.py` — no CPU fallback today.
- A Hugging Face access token, for diarization:
  ```bash
  export HF_TOKEN="your_token_here"
  ```
  `run_alignment.py` reads it from the environment and raises immediately if it's unset.
  It is never hardcoded in source.
- ffmpeg on PATH (same requirement as base WhisperX).
- Six extra Python packages this pipeline needs that **aren't** in this repo's
  `pyproject.toml` (they're only used by `engine/`, not by WhisperX itself):
  ```bash
  uv pip install edlib babel pycountry opentimelineio text_to_num rapidfuzz
  ```
  A fresh `uv sync` alone will not install these — every `engine/`-level import fails
  without them.

### Setup

```bash
uv sync                                                              # base WhisperX
uv pip install edlib babel pycountry opentimelineio text_to_num rapidfuzz  # this pipeline
export HF_TOKEN="your_token_here"

# drop your inputs in place:
#   RECORDINGS/*.{m4a,mp3,wav,mp4,flac,aac}
#   Narration/master_script.txt
```

### Run

```bash
python run_alignment.py                       # Step 1  transcribe + diarize
python run_build_master_database.py            # Step 2  index the master script
python run_build_segment_metadata.py            # Step 3  segment metadata
python run_build_segment_alignment.py           # Step 4  per-segment alignment
python run_phase1.py                            # Steps 5-8  recording placement, timeline layout
python run_build_recording_track_assignment.py  # Step 8  track assignment
python run_build_timeline_export.py             # Step 9  OTIO export

# or, steps 2-4 in one go:
python run_all.py

# review/fix unfamiliar transcript phrases at any point:
python run_review_correction.py
```

Output: `Exports/Master_Aligned_Audio.otio` — import directly into DaVinci Resolve.

#### Chain timeline (`run_chain_timeline.py`)

After steps 1-4 (it reads `Data/segment_alignments.pkl`, `Data/segment_metadata.pkl`,
`Data/alignment_debug.pkl`, `Data/master_database.pkl`, `Meta/Raw_Results/*.json` and
`RECORDINGS/`), the chain timeline places every recording whole, in script order: takes
of the same lines are stacked and aligned on a shared word, continuations are joined
end to end, and recordings it cannot place are listed as unknown (see `docs/design.md`).

```bash
python run_chain_timeline.py [--fps 24] [--format otio|xmeml|both] [--markers]
    [--tighten-pause SECONDS] [--decisions FILE] [--previous-run FILE]
    [--out-dir Exports] [--debug-dir Meta/Debug] [--allow-fallback-durations]
```

| Option | Default | Meaning |
|---|---|---|
| `--fps` | `24` | frame rate of the exported timeline |
| `--format {otio,xmeml,both}` | `otio` | OTIO for DaVinci Resolve, xmeml for Premiere Pro, or both |
| `--markers` | off | add a marker at every break (master words no recording covers) |
| `--tighten-pause SECONDS` | off (butt-join) | a join's first spoken word starts this many seconds after its predecessor's speech end, never later than the butt-join |
| `--decisions FILE` | none | a person's placement choices (below), applied on this run |
| `--previous-run FILE` | none | an earlier `chain_starts.json`; the report lists recordings that moved |
| `--out-dir` | `Exports` | where the timeline files go |
| `--debug-dir` | `Meta/Debug` | where the report and starts file go |
| `--allow-fallback-durations` | off | export even when ffprobe cannot confirm a file's length (clips may be shorter than their files); without it such a run fails before writing |

The decisions file is JSON keyed by **bare file names** (no `RECORDINGS/` prefix). Each
value is `"unknown"` or a master-script word position, `last_word` optional (defaults
to `first_word`):

```json
{
  "New Recording 245.m4a": "unknown",
  "New Recording 262.m4a": {"first_word": 1000, "last_word": 1003}
}
```

A decided position whose words hold none of the recording's matched words is joined
after the recording that ends just before it in the script (a warning says so).

Outputs (written all-or-nothing; earlier files stay if a write fails):

| File | Where | Content |
|---|---|---|
| `Chain_Aligned_Audio.otio` | `--out-dir` | the timeline for DaVinci Resolve (`--format otio` or `both`) |
| `Chain_Aligned_Audio_Premiere.xml` | `--out-dir` | the timeline for Premiere Pro (`--format xmeml` or `both`) |
| `chain_report.txt` | `--debug-dir` | review report: NOTES, unknown recordings, ignored stray segments, breaks, warnings, likely best takes, moves since the previous run, export summary |
| `chain_starts.json` | `--debug-dir` | bare file name -> timeline start in seconds (use it as the next `--previous-run`) |

Unknown recordings sit after the placed ones on a last track named `Unused`.

**Recording order caveat:** when two recordings start on the same script word, the
recording order decides which one is the alignment reference, and that order comes
from the audio files' creation times (then the file name). Copying `RECORDINGS/` can
reset creation times and so move takes. On platforms without a file creation time
(other than Windows), the order is the file name and the report's NOTES say so.

The chain runner never writes `Exports/Master_Aligned_Audio*` or any other Phase 1
output; it only reads the pickles.

#### Tests and the evaluation tool

```bash
python -m pytest tests -q
```

Tests that need the local data in `Data/` and `Meta/` skip when it is absent. Tests
that read the editor's DaVinci Resolve files need the environment variable
`WHISPERX_DRT_DIR` set to the folder holding `PROJECT_VOICELINES_TEST.drt` and
`PROJECT_VOICELINES_FINAL.drt`; without it they skip.

`tools/evaluate_against_editor.py` scores the editor's two timelines and the chain
output on the same rules and writes `docs/evaluation.md`:

```bash
python -m tools.evaluate_against_editor --test <TEST.drt> --final <FINAL.drt> --out docs/evaluation.md
```

`--test` and `--final` are required. Add `--placeholder-paths` to show `<path to ...>`
instead of your local paths in the document's re-run command.

Every stage writes a `.pkl` to `Data/` and a mirrored, human-readable `.json`/`.txt`
report to `Meta/Debug/`. If a stage's output looks wrong, read the debug report first —
not the pickle.

## Walking through a real run

On the current master script (`Narration/master_script.txt`): **2,930 canonical words,
881 unique vocabulary entries.** The IDF table built from that gives the word `"the"` a
weight of **2.93** and a distinctive word like `"discover"` a weight of **7.98** — a
rare word is worth roughly 2.7x as much evidence as a common one when a candidate is
being scored, so a segment that happens to contain three occurrences of "the" doesn't
outscore one that matches a single rare, distinctive phrase.

That IDF table isn't a fixed heuristic — `pipeline/build_master_database.py` computes
it fresh from the actual master script every time the database is rebuilt, so it tracks
whatever script you point the pipeline at.

## Text normalization, in detail

Matching only works if both sides of the comparison canonicalize to the same tokens:

- **Numbers** — `engine/number_normalizer.py` (via `text_to_num`) expands `"$135B"` →
  `"135 billion dollars"` at the token level before anything else runs.
- **Currency** — `engine/currency_expand.py` disambiguates **118 distinct
  symbol-to-ISO-4217-code mappings**, with every currency's spoken name (plural-aware)
  coming from `babel`/`pycountry` — `AUD` → "Australian dollar(s)," never just "dollar."
  Ambiguous bare symbols (`"$"`, `"kr"`, `"K"`, `"Rs"`, `"P"`, `"C$"`) each resolve to one
  explicit, documented default currency, with the non-default alternates named in a
  comment rather than silently lost — override per-project if your source material is
  region-specific (a bare `"kr"` really could be Danish, Norwegian, or Swedish krone).
- **Contractions** — `engine/contractions.py` expands **43 contraction forms**
  ("doesn't" → "does not") so a transcript and a script that spell things differently
  still canonicalize identically.
- **Spelling variants** — `utils/USUK_text_normalizer.py` normalizes US/UK spelling
  differences that ASR output and reference text otherwise disagree on.
- **Known phrase repair** — `engine/phrase_dictionary.py` holds a small curated list of
  multi-word phrases (currently 9) used by the (currently disabled, see Known
  limitations) repair pass to split a run-together unknown word back into its known
  constituent words.

## Architecture

```
engine/                          Pure algorithms — no file I/O, no pickling, no console output
  aligner.py                       Top-level per-recording entry point: routes to the long-recording
                                    strategy (short-recording aggregate strategy is built, disabled)
  candidate_generator.py           N-gram voting: segment words → ranked candidate master positions
  candidate_scoring.py             Scores one candidate against the segment's evidence
  candidate_selection.py           Decides which verified candidate wins across the outer loop
  verifier.py                      Edlib-based verification of candidates for normal-length segments
  long_segment_evaluator.py        Long-segment counterpart to best_window_candidate.py
  long_segment_verifier.py         Long-segment counterpart to verifier.py
  long_segment_window.py           Extracts one contiguous master-script window for long-segment alignment
  best_window_candidate.py         Evaluates up to 3 sentence-bounded windows per candidate
  sentence_window.py               Generates candidate windows as sentence groups around a master index
  sliding_window.py                Generates sliding-window candidate start offsets
  window.py                        Window-bounds clamping helper (currently unused, see Known limitations)
  edlib_alignment.py               Runs one Edlib HW (infix) alignment; documents its is_valid contract
  edlib_traceback.py               Converts an Edlib CIGAR + alignment result into TracebackStep objects
  local_aligner.py                 Cell-by-cell local alignment scoring (dynamic-programming table)
  anchors.py                       Extracts anchor points from a verified alignment's traceback
  boundry_refinment.py             Expands a verified anchor into full segment start/end boundaries
  boundary_estimator.py            Boundary estimation helper used alongside boundry_refinment.py
  confidence.py                    Computes an Alignment's overall confidence score
  scorer.py                        Alignment-level scoring
  fuzzy_matcher.py                 RapidFuzz-based fuzzy word matching, the last-resort candidate source
  entity_recognizer.py             Rule-based entity extraction: a curated known-entity list
                                    plus capitalized-word detection in raw transcript text
  contractions.py                  43 contraction expansions ("doesn't" → "does not")
  currency_expand.py               118 currency symbol → ISO-4217 code mappings + babel/pycountry naming
  number_normalizer.py             Expands written/symbolic numbers ("$135B" → "135 billion dollars")
  canonicalizer.py                 Full text canonicalization pipeline (tokenize, normalize, map)
  lemmatizer.py                    NLTK WordNet lemmatization
  semantic_normalizer.py           Token-level semantic normalization (currently unused, see Known limitations)
  token_expanders.py               Shared token-expansion helpers used by the normalizers above
  phrase_dictionary.py             9 curated known multi-word phrases, used by the repair pass
  repair.py                        Deterministic segment-text repair (merge/split unknown words); disabled
  recording_loader.py              Loads Meta/Raw_Results/*.json into Recording/Segment/Word objects
  segment_builder.py               Shared per-segment metadata builder
  recording_alignment_builder.py   Consolidates per-segment alignments into one RecordingAlignment
  recording_segment_alignment_builder.py  Bridges source-audio timing and master-script positions
  master_timing.py                 A separate alignment problem: real-time anchor placement in the script
  recording_placement.py           Places one whole recording on the timeline via word-level anchors
  recording_timeline_layout.py     Step 4: places every recording as one block on the script-position timeline
  global_timeline.py               Step 5: coverage/gap/overlap analysis across all placed recordings
  editorial_timeline.py            Step 6: ranks overlapping recordings into primary vs. alternate
  audio_clip_planner.py            Step 7: converts editorial decisions into source-media clip plans
  track_assignment.py              Step 8: assigns clips to non-overlapping tracks (primaries on track 0)
  timeline_export.py               Step 9 Layer 1: MultitrackTimelinePlan → frame-space ExportTimeline
  otio_export.py                   Step 9 Layer 2: ExportTimeline → OpenTimelineIO Timeline → .otio file
  alignment_statistics.py          Per-alignment statistics (WER, match ratio, sentence coverage)
  alignment_router.py              Empty stub (unimplemented)
  apply_transcript_corrections.py  Phase 4: applies an approved correction across a token list
  collect_unknown_phrases.py       Phase 2: collects unknown transcript phrases from segment metadata
  find_affected_segments.py        Phase 6: finds every segment containing a given pre-correction phrase
  rebuild_corrected_segments.py    Phase 7: rebuilds only the segments a correction actually affected
  transcript_collection_storage.py Phase 3: persistence for project-specific transcript corrections
  build_idf.py                     compute_idf(): a standalone per-word IDF calculator with no
                                    callers anywhere — duplicates the inline computation now in
                                    pipeline/build_master_database.py (see Known limitations)

pipeline/                        I/O drivers — load pickles, run one engine/ stage, write pickles + reports
  build_master_database.py         Step 2 driver: vocabulary, n-gram index, real per-word IDF table
  build_segment_metadata.py        Step 3 driver: builds SegmentMetadata for every WhisperX segment
  build_segment_alignment.py       Step 4 driver: runs aligner.align_recording() per recording
  build_recording_segment_alignments.py  Alternate Step 4 driver (currently unwired into run_all.py/run_phase1.py)
  build_track_assignment.py        Step 8 driver: runs track_assignment.assign_tracks()
  build_timeline_export.py         Step 9 driver: runs timeline_export.py → otio_export.py, writes reports
  review_corrections.py            Interactive terminal tool for approving transcript corrections

debug/                           Standalone inspection scripts, one per pipeline concern — not a test suite
  debug_alignment.py               Runs candidate generation + verification for one segment, prints every stage
  debug_alignment_summary.py       Summarizes alignment results across many segments
  debug_boundary.py                Inspects boundary-refinement decisions
  debug_candidate_generator.py     Inspects candidate-generation voting
  debug_confidence.py              Inspects confidence-score computation
  debug_edlib.py                   Inspects raw Edlib alignment + CIGAR parsing + traceback construction
  debug_idf.py                     Prints the 50 rarest words by IDF weight from a built database
  debug_lemmatizer.py              Inspects lemmatization output
  debug_master_narration_divergence.py  Diagnoses divergence between master text and its canonical form
  debug_master_narration_mapping.py     Inspects the canonical_mapping between raw and canonical master words
  debug_master_timeline_origin.py  Diagnoses master-timeline anchor placement
  debug_number_normalizer.py       Inspects number/currency expansion output
  debug_recording_placement.py     Inspects whole-recording timeline placement decisions
  debug_traceback.py               Inspects alignment traceback construction
  printer.py                       Shared pretty-printers used across the debug_*.py scripts
  test_contraction_fix.py          Assertion-based sanity checks for contraction expansion (the one real test here)

utils/                           Shared dataclasses, canonicalization, scoring, n-gram generation
  models.py                        Every dataclass in the pipeline (SegmentMetadata, MasterDatabase,
                                    Alignment, ExportTimeline, ...) — 1,100+ lines, pure data definitions
  canonical_pipeline.py            Full text → canonical-words + sentence-boundary pipeline
  normalize.py                     Tokenization and normalization regexes
  scoring.py                       word_idf() lookup, ngram_weight(), the STOPWORDS set
  ngrams.py                        N-gram generation over a word-ID list
  choose_ngram.py                  Decides which n-gram sizes to use for a given segment length
  search.py                        Partial n-gram match search (handles UNKNOWN tokens inside a gram)
  recordings.py                    Groups a flat SegmentMetadata list by recording, preserving order
  debug.py                         ids_to_text() — converts word IDs back into readable text
  USUK_text_normalizer.py          US/UK English spelling normalization
  anchor_scoring.py                Empty stub (unimplemented)
  io.py                            Empty stub (unimplemented)

Root entry points (run_*.py, one per pipeline stage) — thin: load config, call the
matching pipeline/*.py driver. run_all.py chains steps 2-4; run_phase1.py chains
steps 5-8; each remaining step has its own run_build_*.py script.

check_alignment.py, matcher.py, sumsum.py   Standalone/exploratory scripts, not wired into the
                                             pipeline drivers above
test_candidate.py, test_database.py,
test_metadata.py, test_scorer.py            Ad-hoc pickle-inspection scripts (load + print) — not
                                             pytest tests, no assertions; see Known limitations
```

## Data flow

```
RECORDINGS/                    your input — raw audio takes
Narration/master_script.txt    your input — the reference script

Meta/Raw_Results/              WhisperX transcription + diarization, one JSON per recording
Output/Transcripts/            one combined plain-text transcript per recording (human-readable dump)
Meta/Debug/                    human-readable report mirroring every Data/*.pkl stage's output
Meta/errors.log                per-file transcription failures from run_alignment.py

Data/master_database.pkl       vocabulary + n-gram index + per-word IDF (Step 2)
Data/segment_metadata.pkl      per-segment canonical words/IDs (Step 3)
Data/segment_alignments.pkl    per-segment verified alignment (Step 4)
Data/recording_alignments.pkl  per-recording consolidated alignment
Data/global_timeline_map.pkl   coverage/gap/overlap analysis (Step 5)
Data/timeline_plan.pkl         primary/alternate editorial decisions (Step 6)
Data/audio_clip_plan_results.pkl  source-media clip plans (Step 7)
Data/recording_timeline_layouts.pkl / timeline_track_plan.pkl  track assignment (Step 8)
Data/resolve_export_plan.pkl   final export plan (Step 9)

Exports/Master_Aligned_Audio.otio   the deliverable — import into DaVinci Resolve
```

None of `Meta/`, `Data/`, `Exports/`, `Output/`, `RECORDINGS/`, `Narration/` is meant to
be committed — they're all local working data, already excluded in `.gitignore`.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ImportError` on `engine.*` or `pipeline.*` modules | Missing extra deps — `uv pip install edlib babel pycountry opentimelineio text_to_num rapidfuzz` |
| `RuntimeError: HF_TOKEN environment variable not set` | `export HF_TOKEN="..."` before running `run_alignment.py` |
| Alignment looks wrong for a specific segment | Check `Meta/Debug/` for that stage's report first, then run the matching `debug/debug_*.py` script against that segment id directly |
| A recording is missing from the final export | Check `Meta/Debug/resolve_export_plan_debug.json` — missing/unmatched media is logged there, never silently dropped |
| Currency or number text isn't matching | The two sides normalize independently — check whether your format/symbol is covered in `engine/currency_expand.py` or `engine/number_normalizer.py` |
| A currency symbol resolves to a currency you didn't expect | Several bare symbols (`kr`, `K`, `P`, `Rs`, `C$`) have one hardcoded regional default in `engine/currency_expand.py` — override there if your source material is region-specific |

## Known limitations

- **Short-recording routing is built but disabled.** `engine/aligner.py` has a whole
  aggregate-then-align strategy for very short recordings (`align_short_recording`,
  `is_short_recording`, `build_aggregate_segment`) sitting behind a commented-out
  branch — every recording currently routes through the long-recording per-segment
  path regardless of length. Postponed, not broken.
- **The text-repair pass is disabled.** `engine/repair.py`'s `attempt_alignment_repair`
  (merge/split unknown words using `phrase_dictionary.py`) has no live caller — its
  call site in `aligner.py` is commented out.
- **No automated test suite.** The `test_*.py` files at the repo root load a pickle and
  print it — no assertions, no pytest structure. `debug/test_contraction_fix.py` is the
  one file here with real assertions. None of the `engine/`, `pipeline/`, or `utils/`
  logic has unit test coverage yet.
- **`utils/models.py` is 1,100+ lines** — every dataclass in the pipeline in one file.
  Pure data definitions, so low risk, but the natural candidate to split by pipeline
  phase if you're regularly jumping between stages.
- **GPU-only.** `device = "cuda"` is hardcoded in `run_alignment.py`; no CPU fallback.
- **`build_recording_segment_alignments.py`'s driver isn't wired in.** It's a working,
  standalone alternate to the Step 4 path but isn't called from `run_all.py` or
  `run_phase1.py`.
- **A few modules are dead code or empty stubs today**: `engine/window.py`,
  `engine/semantic_normalizer.py`, `engine/alignment_router.py`, `utils/anchor_scoring.py`,
  `utils/io.py`. `matcher.py` and `check_alignment.py` at the repo root implement a
  different, standalone matching approach and aren't called by any pipeline driver.
- **`engine/build_idf.py`'s `compute_idf()` has no callers.** It computes the same
  per-word IDF table that `pipeline/build_master_database.py` now builds inline — worth
  consolidating onto one implementation rather than keeping both.
