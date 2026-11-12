# Decisions

Living document. Updated after every answer. Last updated: 2026-11-09, after the answer to Q12 (2026-11-10). Phase 2 complete; Phase 3 design written (docs/design.md), awaiting user review.

## Decided

| # | Decision | Source |
|---|---|---|
| D1 | The atomic unit is a whole recording file. Recordings are never sliced into segment clips. Segments are evidence for where a whole recording belongs. Any plan that cuts audio is wrong. | Mission constraint 1 |
| D2 | No fabricated timing. A position with no evidence stays unknown. Gaps are not filled with guesses. | Constraint 2 |
| D3 | The existing partial timeline is a regression baseline. Changes must reproduce it exactly unless a difference is approved. | Constraint 4 |
| D4 | Look or ask; never guess. | Constraint 5 |
| D5 | Existing `engine/` modules stay pure. New behaviour goes in new modules or explicit extensions called from the runner. | Constraint 6 |
| D6 | No code before the plan is approved. | Mission brief |
| D7 | `PROJECT_VOICELINES_TEST.drt` is a hand-edited ideal result, i.e. the reference for what a good timeline looks like. It is not pipeline output. The user says it is about 70% of a full ideal timeline that uses all recordings, with the rest removed. | User, Q1 |
| D8 | A full ideal timeline exists. Candidate found on disk (to confirm, Q1c): `PROJECT_VOICELINES_FINAL.drt` (the user's downloads folder; see `WHISPERX_DRT_DIR` in the README): 134 distinct recordings, 9 audio tracks, ends at 1,500.2 s (24 fps). The `TEST` file is a later save (15:32 vs 01:28) holding 67 of its recordings, 40 of them at identical start and track. | User + file inspection |
| D9 | **Method:** `PROJECT_VOICELINES_TEST.drt` is a worked example. The goal is to reverse-engineer the editor's logic and decisions from it, not to match its positions. FINAL is one subjective result and is not to be followed strictly. The solution must generalise to any timeline and to recordings by different people. So the completion metric is agreement on rules (order, stacking, joining), never per-clip start times. | User, Q1c |
| D10 | `PROJECT_VOICELINES_FINAL.drt` (134 recordings) is the full ideal timeline. It is a second worked example, used for cross-checking rules, not as a target. | User, Q1c |
| D11 | **Definition of done** (user-confirmed, Q2), rule-based: (1) every recording is placed, or is listed as "no evidence, position unknown"; (2) recordings follow script order; (3) takes of the same lines start together on separate tracks; (4) continuations join end to start; (5) nothing is sliced. Positions are never compared across speakers or timelines. | User, Q2 |
| D12 | **Time (Q3):** a recording that follows a missing stretch of script starts where the previous recording ends (chaining). No empty time is left for unrecorded lines. Time is purely relative, with no global clock or words-per-second rate. | User, Q3 |
| D13 | Each break where script lines are skipped gets a **marker** on the timeline. Highlighting missing script text is a separate, future software feature and out of scope here. | User, Q3 |
| D14 | Recordings with no evidence for a position ("unused") go **at the end** of the timeline. Exact placement is still to be pinned down (see Q3b). | User, Q3 |
| D15 | **Retakes (Q4):** no take wins. All takes of the same lines are stacked and none is dropped. Track order follows recording order (file creation time, falling back to the file name). Optionally a "likely best take" flag is added; it never moves or removes a clip. | User, Q4 (option C) |
| D16 | **Unused recordings (Q3b):** placed after the last placed clip in time, on a track of their own, back to back. Replaces today's "extra track from 0 s". | User, Q3b (option 1) |
| D17 | **Short fragments (Q5, user):** a recording that is a single short phrase (e.g. "Artificial Intelligence.") is placed where the master script has that phrase **as a whole sentence**. It is not placed at mentions of the phrase inside longer sentences. Refinement for sentence prefixes: Q5b. | User, Q5 |
| D18 | **Fragments (Q5b, user):** any fragment with any match is placed, at any position in a script sentence (not only sentence openings). Fragments are placed; they are not sent to the end. My reading, combined with D17: a **whole-sentence match is preferred**; if there is none, any match is accepted. (Confirm in Q5c.) | User, Q5b |
| D19 | **Ties (Q5c, user):** a fragment with several equally good candidate positions and no whole-sentence match is treated as unknown: it goes to the end (D16) and is listed with its tied candidates for a person to choose. Confirmed: whole-sentence match first (D17), then any match (D18). | User, Q5c |
| D20 | **Stray segments (Q5d, user):** group a long recording's segments into regions in script order. The region with the most support (matched words, confidence) decides placement. Segments outside it are not used for placement but are listed in the report. If no region clearly dominates, the recording is unknown and goes to the end (D19). Thresholds are set in the plan, not fitted to `305`/`273`/`228`. | User, Q5d |
| D21 | **Q6 closed:** tiny recordings are placed (D18) unless tied or unknown (D19). | D18, D19 |
| D22 | **Speakers (Q9, user):** one speaker per project/batch. Placement and track assignment ignore diarization. The speaker label stays as data on each recording and is used in no decision. If voices are mixed later, that is a new feature designed then. | User, Q9 (option 1) |
| D23 | **Output options (Q10, user):** frame rate is a user option (default 24, which the editor's files use, replacing the unconfirmed 25 placeholder); output format is a user choice, with OTIO and xmeml as the formats that exist today; markers (D13) are a user option, on or off. The product is for everyone's use, so none of these is fixed. | User, Q10 |
| D24 | **Track names and metadata (Q10, user: yes):** track names stay unset except the unused-recordings track, which is named so it cannot be mistaken for placed content (D16). Clip metadata keeps the transcript path and adds the "likely best take" flag (D15), plus the unused reason and tied candidates (D19) and ignored stray segments (D20). | User, Q10 |
| D25 | **Human in the loop (Q11, user):** the pipeline never stops mid-run. It writes a review report listing every item that needs a person (tied fragments, no dominant region, stacked takes) with candidates. Optionally, a decisions file (input data only, no hidden state) holds a person's choices, which are applied on the next run. | User, Q11 (A with C) |
| D26 | **Re-runs (Q12, user: A with C):** the timeline is a pure function of its inputs (recordings, script, settings, decisions file), recomputed in full on every run. Expensive per-recording steps (transcription, segment matching) are cached so only new files cost anything. Optionally a "what moved since the last run" report lists recordings whose position changed. | User, Q12 |
| D27 | **Baseline (R1, user):** the `.drt` files are sources of *logic*, not files to reproduce. No byte-for-byte or position-for-position copy is wanted; the new path follows similar logic. Current pipeline output is kept as a frozen reference for the existing path only (to be confirmed in Q7/Q8 reply). Matching bugs are to be diagnosed with the existing test files; fixes go through the approved plan (D6). | User, R1 |
| D28 | **Alignment rule (user):** after matching, a clip is placed so its **first word** (with its own time) lands at the time of the same script word in **another recording that also covers it**. Silent starts and ends of different recordings may overlap; **spoken words of one recording may not overlap the words of another** (except takes reading the same lines, which are aligned on that shared word). Evidence: first-shared-word alignment reproduces the editor within 0.1 s for 51/71 (TEST) and 107/173 (FINAL) pairs; file overlaps are silence-only in 26/27 and 46/51 cases. | User |
| D29 | **Phase 3 approvals (user):** joins are butt-joined by default with optional tightening (`--tighten-pause`); approaches A2, B1, C1, D1 (revised by D28) and E1 approved; A2's effect on the old path is measured and shown before merge; R4 and R5 are out of this plan. Design written to `docs/design.md`. | User |
| D30 | Design approved by the user (2026-11-10). Plan written to `docs/plan.md` (16 tasks plus Task 0); awaiting user approval before any code. | User |

## Open questions

Asked one at a time, in this order. Each carries my recommendation.

| # | Area | Question | Status |
|---|---|---|---|
| Q1 | Done / baseline | How was `PROJECT_VOICELINES_TEST.drt` produced, and is it ground truth? Is "the remaining 30%" the 67 middle recordings it lacks? | **Answered** (D7, D8). Q1c answered: yes, but subjective and not a target (D9, D10). |
| Q2 | Done | Which number is "70%": word coverage (74.6%), sentence coverage (71.7%), or something else? What does 100% look like? | **Answered** (D11) |
| Q3 | Time | What defines time: one global words-per-second rate (today), script order end to end, or a chosen reference recording? What happens at gaps? | **Answered** (D12-D14) |
| Q3b | Unused | "At the end": after the last placed clip in time, on one extra track, back to back? Today `assign_tracks` puts unmatched recordings back to back from 0 s on an extra track, which is not the end. | **Answered** (D16) |
| Q4 | Retakes | Which take wins an overlap (confidence, coverage, completeness, latest, manual)? Are losers dropped or kept on alternate tracks? Example: `208` and `307` both cover words 7-31. | **Answered** (D15) |
| Q5 | Odd recordings | Out-of-order and multi-region recordings: `228`, `228(1)`, `229`, `236(1)`, `273`, `305`. Place, flag, or exclude? | **Answered** (D17); refinement Q5b |
| Q5b | Fragments | A fragment like \"And the craziest part?\" (`214`, `216(1)`) opens a longer script sentence and has no whole-sentence match; the editor placed it beside that sentence. Allowed as a sentence-opening match, or unused? | **Answered** (D18) |
| Q5d | Stray segments | A long recording with one low-confidence segment far from its main region (`305`, `273`, `228`): does the main region decide its position, with the stray segment reported but ignored? | **Answered** (D20) |
| Q6 | Tiny recordings | 18 recordings cover 4 words or fewer (e.g. `215`: 1 word in 6 s). Place them? | **Closed** (D21) |
| Q5c | Ties | Several fragments have equally good candidate positions (`245`-`251`: 4 candidates tied at 0.65; `230(1)`: 2 tied at 1.0; `262`: 10 tied at 0.14). After the whole-sentence preference (D17), what decides among the rest? | **Answered** (D19) |
| Q7 | Script coverage | Is it acceptable for sentences with no recording (22 of 382) to stay empty? Must the timeline follow script order strictly? | **Settled by D12, D13, A5** (empty sentences stay empty with markers; strict script order). Confirm A5 in the final summary. |
| Q8 | Whole-file rule | If two recordings each cover part of a line and keeping one loses content, is the whole-file rule absolute? | **Settled by D1, D15** (no take is dropped, so nothing is lost by keeping whole files). Confirm in the final summary. |
| Q9 | Speakers | Does diarization matter for placement or track assignment? | **Answered** (D22) |
| Q10 | Output | Frame rate (24 in the `.drt`, 25 placeholder in code), format (OTIO / Resolve / XML), track naming, transcript attachment. | **Answered** (D23, D24) |
| Q11 | Human in the loop | Where should the pipeline stop and ask for a manual decision? | **Answered** (D25) |
| Q12 | Rerun | New recordings added later, resumability, determinism. | **Answered** (D26) |

## Assumptions to confirm

| # | Assumption | Evidence | Confirm in |
|---|---|---|---|
| A1 | ~~The `.drt` was generated by an earlier run of this placement idea.~~ **Refuted by the user (D7).** | It contains exactly the recordings whose first master word is below 1129 or at least 2337, plus `305`. Pace about 5% slower. Filename says TEST. | Q1 |
| A2 | **Needs a decision (R1 below).** The current Oct 23 export (134 clips, 10 tracks) is the real current baseline, not the `.drt`. | Re-running the current code in memory reproduces it exactly. | Q1 |
| A3 | "Uncovered" script words (25.4%) are mostly lines nobody recorded, not aligner failures. | Not checked. | Q2 / Q7 |
| A5 | The timeline follows script order strictly. In both `.drt` files the only order breaks are `305`, `273` (stray-segment recordings) and `262` (unused, at the end); no real exception. Missing script stays empty (D12, D13). | Q7 |
| A4 | Overlapping takes are meant to stay on separate tracks until a winner rule exists. | `assign_tracks` docstring: no recording is ranked above another. | Q4 |

## Glossary

Extends `GLOSSARY.md` at the repo root (Recording, Master script, Master-script position, Whole-recording placement, Speaking rate, Unmatched recording, Timeline, Track, Overlap, Timeline export). New terms used by the analysis:

| Term | Meaning |
|---|---|
| Anchor | One matched master-script word paired with the time it is spoken in a recording. Evidence for placement. |
| Offset | Where a recording's file starts on the timeline, from the median of its three opening anchors. |
| Drift | Median distance in seconds between a recording's matched words and their script times at its offset. |
| Take / retake | A recording reading lines another recording also reads. File names `N` and `N(1)` often, but not always, mark takes. |
| Coverage depth | How many different recordings cover one master word. |
| Out-of-order recording | A recording whose segments map to master positions that do not increase with audio time. |
| Baseline | The timeline that must be reproduced exactly: the current Phase 1 output until Q1 says otherwise. |

## To resolve before Phase 3

| # | Item | Why it matters |
|---|---|---|
| R1 | **Regression baseline vs new behaviour.** Constraint 4 says changes must reproduce the existing timeline exactly. D12 (chaining) and D16 (unused at the end) deliberately change how times are computed, so the pipeline's current output (Oct 23: global rate, 134 clips, 10 tracks) will not be reproduced by the new behaviour. | Proposed: freeze the current output as a regression baseline for the *existing* path, which stays runnable unchanged; verify the *new* path with the rule checks of D11 on `TEST` and FINAL instead of position comparison (D9). Needs your approval as an explicit difference. |
| R2 | **Resolved:** A3 refuted. About 95% of the 25.4% uncovered words come from the `refine_boundary` bug (gap-analysis 7.1). Coverage would be 98.7% with corrected ranges. | Matcher fix needed. |
| R3 | **Resolved:** root cause is `refine_boundary` pinning both boundaries to a digit (gap-analysis 7.1). 155 segments, 86 recordings. | Fix goes through the plan, with a failing test first. |
| R4 | Re-measure after the range fix (7.3). 16 consecutive pairs in `TEST` (26 in FINAL) are neither clean continuations nor clean retakes. | Rule for partial overlaps not understood yet. |
| R5 | `Timeline 1.drt` (132 recordings) not examined. | May be an earlier draft; could show how the editor's choices changed. |
| R6 | Your earlier "removed near the end" vs what I measured: the 67 recordings missing from `TEST` sit in the middle of FINAL (553-1,190 s). | Confirm the reading. |
