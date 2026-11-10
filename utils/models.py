from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ==========================================================
# MASTER DATABASE
# ==========================================================

@dataclass(slots=True)
class MasterDatabase:

    # Database version
    version: int

    # Total words in master script
    word_count: int

    # Unique vocabulary size
    vocabulary_size: int

    # Vocabulary
    word_to_id: dict[str, int]
    id_to_word: list[str]

    # Entire master script as word IDs
    master_word_ids: list[int]

    # Inverted index
    search_index: dict[int, dict[tuple[int, ...], list[int]]]

    # N-gram frequencies
    ngram_frequency: dict[int, dict[tuple[int, ...], int]]

    # ----------------------------
    # Metadata (V2)
    # ----------------------------

    # Importance score for every word
    word_idf: dict[int, float]

    # Word IDs considered stopwords
    stopword_ids: set[int]

    # Word IDs recognised as entities
    entity_ids: set[int]

    # Phrase lookup
    # Example:
    # (23,81) -> "machine learning"
    phrase_index: dict[tuple[int, ...], str]

    # ----------------------------
    # Metadata (V3)
    # ----------------------------

    canonical_words: list[str]

    master_canonical_mapping: list[str]

    master_sentence_ids: list[int]

    sentence_ranges: list[tuple[int, int]]

    master_canonical_words: list[str]


# ==========================================================
# SEGMENT
# ==========================================================

@dataclass(slots=True)
class SegmentMetadata:
    id: int
    recording_file: str
    text: str
    words: list[str]
    canonical_words: list[str]
    canonical_mapping: list[int]
    word_ids: list[int]
    unknown_words: list[str]


# ==========================================================
# EVIDENCE
# ==========================================================

@dataclass(slots=True)
class Evidence:
    offset: int
    master_position: int
    gram_ids: Tuple[int, ...]
    gram_text: str
    ngram_size: int
    weight: float


@dataclass(slots=True)
class Vote:
    score: float = 0.0
    evidence: List[Evidence] = field(default_factory=list)

# ==========================================================
# CANDIDATE
# ==========================================================

@dataclass(slots=True)
class Candidate:
    start: int
    score: float
    matches: int
    evidence: List[Evidence] = field(default_factory=list)




# ==========================================================
# LOCAL ALIGNMENT
# ==========================================================

@dataclass(slots=True)
class LocalAlignment:

    # Window searched
    window_start: int
    window_end: int

    # Final boundaries
    master_start: int
    master_end: int

    # Segment boundaries
    segment_start: int
    segment_end: int

    # Alignment statistics
    score: float

    matches: int
    substitutions: int
    insertions: int
    deletions: int

    # Traceback operations
    operations: list[str]



# ==========================================================
# TRACEBACK
# ==========================================================

@dataclass(slots=True)
class TracebackStep:

    segment_index: int | None

    master_index: int | None

    segment_word: int | None

    master_word: int | None

    operation: str


@dataclass(slots=True)
class TracebackResult:

    similarity: float

    score: float

    master_anchor: int

    segment_anchor: int

    verified_words: int

    matched_word_ids: list[int]

    operations: list[str]

# ==========================================================
# STATISTICS
# ==========================================================

@dataclass(slots=True)
class AlignmentStatistics:

    # --------------------------------------------------
    # Edit statistics
    # --------------------------------------------------

    matches: int

    substitutions: int

    insertions: int

    deletions: int

    unknown: int

    # --------------------------------------------------
    # Segment statistics
    # --------------------------------------------------

    total_segment_words: int

    longest_match_run: int

    match_ratio: float

    coverage: float

    word_error_rate: float

    # --------------------------------------------------
    # Window statistics
    # --------------------------------------------------

    window_length: int

    aligned_window_length: int

    unused_left: int

    unused_right: int

    window_compactness: float



# ==========================================================
# ALIGNMENT
# ==========================================================

@dataclass(slots=True)
class AnchorMatch:

    segment_index: int

    master_index: int

    run_length: int

    traceback_start: int

    traceback_end: int

    score: float


@dataclass(slots=True)
class Alignment:
    segment_id: int

    # Candidate that passed verification
    candidate: Candidate

    # Verification similarity
    similarity: float

    # Gives list of Anchor Matches
    anchors: list[AnchorMatch]


    traceback: list[TracebackStep]

    statistics: AlignmentStatistics


    # Anchor information
    master_anchor: int
    segment_anchor: int

    # Number of words verified
    verified_words: int


@dataclass(slots=True)
class EdlibAlignment:

    edit_distance: int

    cigar: str

    start: int

    end: int

    is_valid: bool


@dataclass(slots=True)
class SegmentAlignment:

    # Segment ID
    segment_id: int

    # Recording this segment belongs to
    recording_file: str

    # Best location in master script
    master_start: int
    master_end: int

    # Final similarity
    confidence: float

    # Number of candidates evaluated
    candidate_count: int

    # Verification passed?
    verified: bool

    # Candidate rank that won
    best_candidate: int

    word_count: int
    
    # Recording-level global optimization preparation
    top_candidates: list[Candidate] = field(default_factory=list)
    alternative_alignments: list[float] = field(default_factory=list)


@dataclass(slots=True)
class RecordingAlignment:

    recording_file: str

    first_word: int

    last_word: int

    matched_segments: int

    confidence: float

    coverage: float


# ==========================================================
#   RECORDING (raw WhisperX representation, Phase 1 Step 1)
# ==========================================================
#
# These represent the physical audio structure -- timing -- as
# opposed to SegmentMetadata, which is the text/alignment
# representation. The same segment id connects a RecordingSegment to
# its SegmentMetadata counterpart (see engine/recording_loader.py for
# how that id is assigned, and an important caveat about it).

@dataclass(slots=True)
class RecordingWord:

    word: str

    start: float
    end: float

    score: float | None
    speaker: str | None


@dataclass(slots=True)
class RecordingSegment:

    id: int

    recording_file: str

    start: float
    end: float

    text: str

    words: list[RecordingWord]

    speaker: str | None


@dataclass(slots=True)
class Recording:

    recording_file: str

    segments: list[RecordingSegment]

    # Full media length in seconds (ffprobe), falling back to the last
    # timed word's end only when the file can't be probed. This is the
    # source_end of every exported clip -- the whole file, never a
    # transcript-derived sub-range.
    duration: float


# ==========================================================
#   EVALUATE WINDOW SEGMENTS
# ==========================================================

@dataclass
class WindowEvaluation:

    window_start: int

    traceback: list[TracebackStep]

    statistics: AlignmentStatistics

    candidate_score: float

    alignment_result: EdlibAlignment





@dataclass
class NormalizedTokens:

    canonical_words: list[str]

    canonical_mapping: list[int]




# ==========================================================
#   TEXT NORMALIZATION PROCESS
# ==========================================================

@dataclass
class CanonicalResult:
    original_text: str

    # before anything
    raw_words: list[str]

    # after punctuation/lowercase cleanup
    normalized_words: list[str]

    # after number conversion
    number_normalized_words: list[str]

    # final alignment representation
    canonical_words: list[str]

    # mapping back to original tokens
    canonical_mapping: list[int]




# ==========================================================
#   CORECT SEGMENT TEXT
# ==========================================================

@dataclass
class UnknownOccurrence:
    """
    A single occurrence of an unknown phrase within one transcript segment.
 
    `token_start` / `token_end` are inclusive indices into that
    segment's `canonical_words`, so a reviewer (or downstream tooling)
    can locate exactly where the phrase appeared.
    """
 
    segment_id: int
    unknown_tokens: list[str]
    transcript_context: str
    master_context: str
    token_start: int
    token_end: int
 
 
@dataclass
class UnknownPhrase:
    """
    An unknown phrase aggregated across every segment it appears in.
 
    `phrase` is the lowercase, space-joined canonical form used as the
    grouping key (e.g. "chad gpt"). `frequency` is `len(occurrences)`;
    it's kept as its own field (rather than computed each time) only
    because it's the primary sort key `collect_unknown_phrases` uses,
    and duplicating a `len()` call is cheap and avoids recomputation
    across every consumer of this dict.
    """
 
    phrase: str
    frequency: int
    occurrences: list[UnknownOccurrence] = field(default_factory=list)
 
 
@dataclass
class TranscriptCorrection:
    """
    A single project-specific correction: replace `original_tokens`
    (as they appear in the transcript, post US/UK + number
    normalization) with `corrected_tokens`.
 
    This is the in-memory / review-time representation. On disk,
    corrections are stored as a plain
    `{tuple(original_tokens): corrected_tokens}` dict (see
    `engine/transcript_correction_storage.py`) -- `TranscriptCorrection`
    itself is not duplicated into that file, per the "don't store
    duplicate information" requirement.
    """
 
    original_tokens: list[str]
    corrected_tokens: list[str]
 

# ==========================================================
#   RECORDING/SEGMENT ALIGNMENT VIEW (Phase 1 Step 2)
# ==========================================================
#
# DEVIATION FROM THE GIVEN DRAFT, FLAGGED EXPLICITLY:
# master_start/master_end/confidence/verified/word_count on
# RecordingSegmentAlignment, and recording_alignment on
# RecordingAlignmentView, are Optional here even though the original
# spec drafted them as required. The spec's own Section 20 requires
# unmatched segments (and, by the same logic, fully-unmatched
# recordings) to remain visible in the output rather than being
# dropped, specifically so gaps in a recording's coverage can be
# located later -- but a segment/recording with no SegmentAlignment at
# all has no real value to put in those fields. Optional is the direct
# fix for that; the alternative (a sentinel like master_start=-1) was
# considered and rejected as less explicit than None, given -1 is
# already used as a "no value" sentinel elsewhere in this project's
# traceback/alignment code for a different meaning (INSERT/DELETE
# placeholders), which risks confusion.

@dataclass(slots=True)
class RecordingSegmentAlignment:

    segment_id: int

    recording_file: str

    # Source-recording timing (Step 1, always known)
    recording_start: float
    recording_end: float

    # Master-script location -- None if this segment has no usable
    # SegmentAlignment (unmatched; see engine/recording_alignment_builder.py's
    # is_usable_segment_alignment for the exact usability check reused here).
    master_start: int | None
    master_end: int | None

    # Alignment evidence -- None/False for an unmatched segment.
    confidence: float | None
    verified: bool

    # Segment word count. For a matched segment this is
    # SegmentAlignment.word_count (canonical word count); for an
    # unmatched segment there is no SegmentAlignment to take it from,
    # so it falls back to len(RecordingSegment.words) -- the raw
    # WhisperX word-timestamp count, which can differ slightly from
    # the canonical count (see recording_loader.py's note on words
    # that fail WhisperX's own word-level alignment).
    word_count: int

    # Optional later-use information -- distinct master sentence ids
    # overlapped by [master_start, master_end], in order of first
    # appearance. Empty for an unmatched segment, or if no
    # MasterDatabase was supplied when building this view.
    covered_sentence_ids: list[int] = field(default_factory=list)


@dataclass(slots=True)
class RecordingAlignmentView:

    recording_file: str

    # None if the recording has zero usable segment alignments --
    # still a real, inspectable object (all its segments will be
    # unmatched), not omitted, per Section 20.
    recording_alignment: RecordingAlignment | None

    segments: list[RecordingSegmentAlignment]


# ==========================================================
#   RECORDING PLACEMENT (Phase 1 Step 3)
# ==========================================================

@dataclass(slots=True)
class RecordingPlacement:

    recording_file: str

    # Master-script extent
    master_first_word: int
    master_last_word: int

    # Timeline placement
    timeline_start: float
    timeline_end: float

    # Evidence
    confidence: float
    coverage: float

    # Number of aligned segments supporting placement
    matched_segments: int

    # Anchor count actually used (after outlier rejection)
    anchor_count: int

    # Whether placement passed the consistency check
    reliable: bool

    # Median distance (seconds) of this take's matched words from their
    # script times at this placement. 0 = every word on time.
    median_word_drift: float



# ==========================================================
#   RECORDING PLACEMENT (Phase 1 Step 4)
# ==========================================================

@dataclass(slots=True)
class TimelineSegment:

    # Original segment identity
    segment_id: int

    # Physical recording
    recording_file: str

    # Native timing inside the source recording
    recording_start: float
    recording_end: float

    # Projected timing on the master timeline
    timeline_start: float
    timeline_end: float

    # Original transcription
    text: str

    # Speaker information
    speaker: str | None

    # Alignment evidence already computed earlier
    master_start: int | None
    master_end: int | None

    confidence: float | None

    verified: bool



@dataclass(slots=True)
class RecordingTimelineLayout:

    recording_file: str

    # Global placement from Step 3
    offset: float

    # Complete projected extent
    timeline_start: float
    timeline_end: float

    # Reliability inherited from Step 3
    confidence: float
    coverage: float
    reliable: bool

    # All source segments projected onto timeline
    segments: list[TimelineSegment]


# ==========================================================
#   GLOBAL TIMELINE MAP (Phase 1 Step 5)
# ==========================================================
#
# Pure timeline geometry over an already-placed set of recordings.
# No alignment, no candidate generation, no track/duplicate
# resolution -- this only describes what the current placements
# collectively cover, where they're missing, and where they
# collide. Step 6 consumes `conflicts` to decide what to do about
# them; this step never decides that itself.

@dataclass(slots=True)
class TimelineCoverageInterval:

    start: float
    end: float

    # Every TimelineSegment.segment_id that contributed to this
    # merged interval (order of discovery, not deduplicated -- a
    # segment_id is unique per segment so there's nothing to dedupe).
    segment_ids: list[int]

    # Distinct recording_files that contributed, in order of first
    # appearance. Two or more entries here does NOT by itself mean a
    # conflict -- e.g. two segments from the same recording can share
    # an interval. See TimelineConflict for the actual duplicate
    # signal.
    recording_files: list[str]


@dataclass(slots=True)
class TimelineGap:

    start: float
    end: float

    duration: float


@dataclass(slots=True)
class TimelineConflict:

    start: float
    end: float

    duration: float

    # Every segment active during [start, end), across however many
    # recordings are involved.
    segment_ids: list[int]

    # Distinct recording_files active during [start, end).
    # len(recording_files) >= 2 is exactly what makes this a real
    # conflict (see recording_alignment_builder's same-recording
    # overlap distinction) -- a region where only one recording's
    # segments overlap each other never becomes a TimelineConflict.
    recording_files: list[str]


@dataclass(slots=True)
class GlobalTimelineMap:

    # Extent of the placed material itself (earliest timeline_start /
    # latest timeline_end across all projected segments) -- not
    # master-script position zero, and not padded with speculative
    # leading/trailing gaps (see TimelineGap's build note).
    timeline_start: float
    timeline_end: float

    # Layer 1 -- every projected segment, flattened across all
    # recordings, sorted chronologically.
    segments: list[TimelineSegment]

    # Layer 2 -- merged coverage: where at least one recording
    # offers material.
    coverage: list[TimelineCoverageInterval]

    # Observable holes between two coverage intervals.
    gaps: list[TimelineGap]

    # Layer 3 -- where two or more DIFFERENT recordings simultaneously
    # offer material. Consumed by Step 6.
    conflicts: list[TimelineConflict]


# ==========================================================
#   EDITORIAL RESOLUTION (Phase 1 Step 6)
# ==========================================================
#
# Turns a GlobalTimelineMap (Step 5 -- purely descriptive: what's
# covered, missing, or overlapping) into a single ordered editorial
# plan: for every region of the known timeline, which existing source
# should represent it. Still no audio is cut, no track is assigned,
# no recording is moved or stretched -- this only decides *what*
# should be used, not *how* it gets physically extracted (Step 7+).

@dataclass(slots=True)
class TimelineDecisionRegion:
    """
    An atomic slice of the timeline where the SET of available
    TimelineSegments does not change. Built from every segment's own
    start/end boundaries, so by construction nothing can appear or
    disappear partway through a region. No decision has been made yet
    -- this only says "between these two times, these are the
    choices."
    """

    start: float
    end: float

    candidates: list[TimelineSegment]


@dataclass(slots=True)
class TimelineSelection:
    """
    The result of resolving one TimelineDecisionRegion: which source
    (if any) represents this stretch of the timeline, and why.

    `recording_file` is the actual identity of this selection --
    that's what the eventual audio-clip stage keys off of, together
    with `start`/`end`, to derive a source range from that
    recording's placement offset.

    `representative_segment_id`/`representative_verified`/
    `representative_confidence`/`representative_score` describe the
    ONE TimelineSegment that anchored this decision -- NOT a claim
    that the whole [start, end) span came from a single segment.
    After `_merge_adjacent()` collapses several contiguous regions
    that all chose the same recording into one TimelineSelection,
    these fields still only reflect whichever segment anchored the
    FIRST of those regions. Treat them as debugging/provenance, never
    as "the segment behind this span."

    All representative_* fields (and `recording_file`) are None
    together when `reason == "missing_coverage"` -- an explicit,
    chronologically-inline gap rather than an object that downstream
    code has to reconstruct by diffing selections against the master
    extent.

    Each non-gap selection is one WHOLE recording (see
    engine/editorial_timeline.py). `reason` is one of:
        single_available -- no other recording overlaps it
        primary          -- won its overlap against >=1 competitor
        alternate        -- lost to an overlapping primary; kept, and
                            placed on a separate track in Step 8
        missing_coverage -- no recording covers this span (a real gap)
    """

    start: float
    end: float

    recording_file: str | None

    representative_segment_id: int | None

    representative_verified: bool | None
    representative_confidence: float | None

    representative_score: float | None

    reason: str


@dataclass(slots=True)
class EditorialTimeline:
    """
    The complete Step 6 output: one ordered, gap-inclusive list of
    TimelineSelections spanning [timeline_start, timeline_end] (the
    same extent as the GlobalTimelineMap it was built from).
    """

    timeline_start: float
    timeline_end: float

    selections: list[TimelineSelection]


# ==========================================================
#   AUDIO CLIP PLANNING (Phase 1 Step 7)
# ==========================================================
#
# Translates each non-gap TimelineSelection into one WHOLE-recording
# clip: source range is always [0, recording duration], placed at a
# single real-seconds timeline offset (see engine/audio_clip_planner.py).
# Still pure timeline geometry -- no audio is opened, cut, or
# stretched, and no track/export decision is made here.

@dataclass(slots=True)
class AudioClipPlan:
    """
    One validated source-media clip instruction: a promise that
    [source_start, source_end] in `recording_file` is exactly
    [timeline_start, timeline_end] on the master timeline, with no
    implied time-stretching (source_duration == timeline_duration,
    within tolerance).
    """

    recording_file: str

    source_start: float
    source_end: float

    timeline_start: float
    timeline_end: float

    source_duration: float
    timeline_duration: float

    # Best-effort provenance carried over from the originating
    # TimelineSelection.representative_segment_id. NOT the full set
    # of original segments a merged selection may have spanned --
    # Step 6's merge only keeps one representative id, per the same
    # "segment_id becomes misleading after merging" issue already
    # addressed there. Empty if the selection had none.
    segment_ids: list[int]

    confidence: float | None
    reason: str

    # Informational only, never cut boundaries: the master-script word
    # range this recording covers, and its full combined transcript.
    master_first_word: int | None
    master_last_word: int | None
    transcript_file: str


@dataclass(slots=True)
class AudioClipPlanResult:
    """
    Per-selection outcome of attempting to build an AudioClipPlan --
    lets a batch run finish and report every problem at once instead
    of aborting at the first bad clip.

    `clip` is populated only when every validation check passed; a
    non-empty `errors` means `clip` is None. The remaining fields
    describe what was ATTEMPTED even on failure, so a debug report
    can show a calculated-but-rejected source range (e.g. a negative
    source_start) rather than just an error string.
    """

    recording_file: str

    timeline_start: float
    timeline_end: float

    placement_offset: float | None

    attempted_source_start: float | None
    attempted_source_end: float | None

    clip: AudioClipPlan | None
    errors: list[str]


@dataclass(slots=True)
class TimelinePlan:
    """
    The complete Step 7 output.

    `clips` holds every successfully validated AudioClipPlan.
    `results` holds one AudioClipPlanResult per non-gap selection,
    valid or not -- the place to look for anything that failed
    validation. Gaps are deliberately not duplicated here: the
    EditorialTimeline this was built from remains the authoritative
    record of exactly where they occur.
    """

    timeline_start: float
    timeline_end: float

    clips: list[AudioClipPlan]
    results: list[AudioClipPlanResult]


# ==========================================================
#   TRACK ASSIGNMENT (Phase 1 Step 8)
# ==========================================================
#
# Lays AudioClipPlans out across audio tracks such that no two clips
# on the same track overlap in timeline time, while overlapping or
# duplicate recordings remain fully available on separate tracks
# rather than one silently overwriting or deleting the other. Pure
# interval-scheduling geometry -- no audio is opened, no track is
# named for a real DAW, no FFmpeg/OTIO/XML is produced, and Step 6's
# editorial winners are not re-litigated here.

@dataclass(slots=True)
class TimelineTrackPlan:
    """
    One track's contents: every clip assigned to it, in chronological
    order, guaranteed non-overlapping by construction.

    `name` is deliberately just a slot for later, editor-independent
    of any particular export target -- e.g. "A1"/"A2" for Resolve, or
    "PRIMARY"/"ALTERNATE 1" under a future primary-track policy. It's
    None until an export layer decides to fill it in.
    """

    track_index: int

    name: str | None

    clips: list[AudioClipPlan]


@dataclass(slots=True)
class MultitrackTimelinePlan:
    """
    The complete Step 8 output: every input AudioClipPlan assigned to
    exactly one track, with source ranges, timeline ranges, and
    editorial provenance (from Step 7) left untouched.
    """

    timeline_start: float
    timeline_end: float

    tracks: list[TimelineTrackPlan]


# ==========================================================
#   FINAL EXPORT (Phase 1 Step 9)
# ==========================================================
#
# Translates the already-decided MultitrackTimelinePlan (seconds,
# 0-based track indices, editor-independent) into an export-neutral
# frame-based representation, then into OpenTimelineIO. No alignment
# is redone, no new winner is chosen, no audio is stretched -- this
# stage only converts coordinate systems and validates that the
# conversion didn't introduce anything (e.g. frame-rounding overlap)
# that wasn't already true of the source plan.

@dataclass(slots=True)
class TimelineExportSettings:
    """
    Explicit export configuration. fps has no default -- the exporter
    must never guess a frame rate; that decision belongs to whoever
    is producing the deliverable.
    """

    fps: float
    timeline_name: str

    sample_rate: int | None = None

    # Whether a clip may legitimately sit at a negative timeline
    # position. Default False: this pipeline's timeline origin is
    # 0 seconds (Step 9.22) and a negative position almost always
    # indicates an upstream problem, not a valid edit.
    allow_negative_timeline: bool = False


@dataclass(slots=True)
class ExportClip:
    """
    One clip in frame-space, ready for an editor-specific exporter
    (OTIO, Resolve API, ...). The _seconds fields are the original
    AudioClipPlan values, retained purely for diagnostics -- frame
    values are authoritative for anything actually written to an
    export format.
    """

    recording_file: str

    source_start_frame: int
    source_end_frame: int

    timeline_start_frame: int
    timeline_end_frame: int

    track_index: int

    source_start_seconds: float
    source_end_seconds: float

    timeline_start_seconds: float
    timeline_end_seconds: float

    segment_ids: list[int]

    reason: str

    # Copied through from AudioClipPlan (informational only).
    master_first_word: int | None
    master_last_word: int | None
    transcript_file: str


@dataclass(slots=True)
class ExportTrack:
    track_index: int
    clips: list[ExportClip]


@dataclass(slots=True)
class ExportTimeline:
    """
    The complete Step 9 production artifact: a validated, frame-space
    timeline ready to be handed to an editor-specific exporter. Track
    ordering matches TimelineTrackPlan.track_index; mapping to
    external naming (e.g. Resolve's "A1"/"A2") is an exporter concern,
    not represented here.
    """

    name: str
    fps: float

    timeline_start_frame: int
    timeline_end_frame: int

    timeline_start_seconds: float
    timeline_end_seconds: float

    tracks: list[ExportTrack]


@dataclass(slots=True)
class ExportClipResult:
    """
    Per-clip outcome of attempting to build an ExportClip -- same
    "never abort the batch over one bad item" pattern as Step 7's
    AudioClipPlanResult. `clip` is None exactly when `errors` is
    non-empty. `warnings` can be non-empty even on success (e.g. a
    1-frame source/timeline duration rounding difference -- allowed,
    but worth surfacing).
    """

    recording_file: str
    track_index: int

    timeline_start_seconds: float
    timeline_end_seconds: float

    clip: ExportClip | None
    errors: list[str]
    warnings: list[str]


@dataclass(slots=True)
class ExportPlanResult:
    """
    Batch outcome of converting a MultitrackTimelinePlan into an
    ExportTimeline.

    `export_timeline` is None only when the top-level timeline extent
    itself is malformed (timeline_end < timeline_start) -- there's no
    valid coordinate system to place anything in at all. Otherwise
    it's always populated, containing whichever clips/tracks passed
    validation.

    A same-track overlap (in seconds OR in frame-space after
    rounding) is NOT attributed to one clip -- silently dropping one
    side of a collision would hide which one is actually wrong, so
    the entire affected track is excluded from `export_timeline` and
    the collision is recorded in `errors` instead. Per-clip problems
    (bad source/timeline range, duration mismatch) only exclude that
    one clip; see `clip_results` for the full attempt log, success or
    failure, of every clip.
    """

    export_timeline: ExportTimeline | None

    clip_results: list[ExportClipResult]

    errors: list[str]
    warnings: list[str]


@dataclass(slots=True)
class OtioBuildResult:
    """
    Outcome of converting a validated ExportTimeline into an actual
    OpenTimelineIO object -- the layer where real filesystem paths
    become external media references, so this is also where "does
    this source file actually exist" gets checked (Step 9.30). Never
    None; a clip whose media is missing is simply excluded from
    `otio_timeline` and recorded in `missing_media`, following the
    same "report, don't silently continue" policy as everywhere else
    in this stage.
    """

    otio_timeline: object | None  # opentimelineio.schema.Timeline

    clips_written: int
    clips_skipped: int

    missing_media: list[str]
    errors: list[str]   


KIND_UNKNOWN = "unknown"
KIND_POSITION = "position"


@dataclass(frozen=True)
class Decision:
    """A person's placement choice for one recording (decisions file, D25)."""

    kind: str  # "unknown" or "position"
    first_word: int | None = None
    last_word: int | None = None
