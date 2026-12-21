"""
ScriptAnchor web UI — local FastAPI application.

Start with: python run_web.py
Runs at:    http://localhost:8000
"""

import asyncio
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent          # D:\whisperX
TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"
CONFIG_FILE = ROOT / ".web_config.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.collect_unknown_phrases import collect_unknown_phrases
from engine.conflict_groups import ConflictGroup, group_conflicts
from engine.conflict_resolution import word_time
from engine.find_affected_segments import find_affected_segments
from engine.preview_clip import ffmpeg_trim_args
from engine.recording_alignment_builder import is_usable_segment_alignment
from engine.recording_loader import load_all_recordings
from engine.recording_placement import collect_anchors
from engine.rebuild_corrected_segments import rebuild_corrected_segments
from engine.suggest_phrase_correction import best_match
from engine.transcript_collection_storage import load_transcript_corrections, upsert_correction
from utils.conflict_decisions_file import (
    ConflictAssignment,
    ConflictDecision,
    load_conflict_decisions,
    save_conflict_decision,
    validate_assignments,
)
from utils.models import SegmentAlignment, TranscriptCorrection
from utils.phase1_inputs import load_by_id

AUTO_CORRECT_THRESHOLD = 0.85
MASTER_WINDOW = 10  # words of master-script context each side, for display + scoring
MASTER_DATABASE_FILE = ROOT / "Data" / "master_database.pkl"
SEGMENT_METADATA_FILE = ROOT / "Data" / "segment_metadata.pkl"
SEGMENT_ALIGNMENTS_FILE = ROOT / "Data" / "segment_alignments.pkl"
ALIGNMENT_DEBUG_FILE = ROOT / "Data" / "alignment_debug.pkl"
RAW_RESULTS_DIR = ROOT / "Meta" / "Raw_Results"
CONFLICT_DECISIONS_FILE = ROOT / "Data" / "conflict_decisions.json"

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="ScriptAnchor")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ── Job state (single-user local app) ─────────────────────────────────────────
_log: list[str] = []
_running: bool = False
_done: bool = False
_error: str | None = None
_master_script: str = ""
WORD_COVERAGE_FILE = ROOT / "Meta" / "Debug" / "chain_word_coverage.json"
_recordings_by_file: dict = {}  # recording_file -> Recording; lazily filled, whole Raw_Results dir is slow to reparse per request

# Review-correction pause (between Stage 2 and Stage 3)
_awaiting_review: bool = False
_unknown_phrases: dict = {}  # phrase_key -> {original_tokens, frequency, transcript_context, master_context}
_segment_metadata = None     # held in memory across /review/apply calls, re-pickled on each change
_affected_recordings: set = set()  # recordings touched by a correction this run; scopes realignment
_pipeline_python: str = ""
_pipeline_env: dict = {}


# ── Config helpers ─────────────────────────────────────────────────────────────

def _load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_config(data: dict) -> None:
    CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def landing(request: Request):
    return templates.TemplateResponse(request, "landing.html", {})


@app.get("/app", response_class=HTMLResponse)
async def index(request: Request):
    cfg = _load_config()
    return templates.TemplateResponse(
        request,
        "index.html",
        context={
            "hf_token": cfg.get("hf_token", ""),
            "recordings_dir": cfg.get("recordings_dir", ""),
            "master_script": cfg.get("master_script", ""),
            "running": _running,
            "done": _done,
            "error": _error,
        },
    )


@app.get("/audio/{filename}")
async def serve_audio(filename: str):
    """Serve .m4a recordings for the landing page demo."""
    safe_name = Path(filename).name
    path = ROOT / "RECORDINGS" / safe_name
    try:
        path.resolve().relative_to((ROOT / "RECORDINGS").resolve())
    except ValueError:
        return HTMLResponse("Access denied.", status_code=403)
    if not path.exists():
        return HTMLResponse(f"File not found: {safe_name}", status_code=404)
    return FileResponse(str(path), media_type="audio/mp4")


@app.post("/run", response_class=HTMLResponse)
async def run(
    request: Request,
    background_tasks: BackgroundTasks,
    recordings_dir: str = Form(""),
    master_script: str = Form(...),
    hf_token: str = Form(...),
    recordings_files: list[UploadFile] = File(default=[]),
):
    global _running, _done, _log, _error, _master_script

    if _running:
        return HTMLResponse(
            "<div class='err'>A job is already running. Refresh to watch it.</div>"
        )

    if not hf_token.strip():
        return HTMLResponse("<div class='err'>HuggingFace token is required.</div>")

    if not master_script.strip():
        return HTMLResponse("<div class='err'>Master script cannot be empty.</div>")

    # Determine source of recordings: uploaded files or path
    uploaded = [f for f in recordings_files if f.filename]
    m4a_uploaded = [f for f in uploaded if f.filename.lower().endswith(".m4a")]

    if m4a_uploaded:
        # Save uploaded .m4a files to ROOT/RECORDINGS/
        dest_dir = ROOT / "RECORDINGS"
        dest_dir.mkdir(parents=True, exist_ok=True)
        for uf in m4a_uploaded:
            content = await uf.read()
            (dest_dir / Path(uf.filename).name).write_bytes(content)
        effective_dir = str(dest_dir)
        m4a_count = len(m4a_uploaded)
    elif recordings_dir.strip():
        rec_path = Path(recordings_dir.strip())
        if not rec_path.exists() or not rec_path.is_dir():
            return HTMLResponse(
                f"<div class='err'>Folder not found: <code>{rec_path}</code></div>"
            )
        m4a_count = len(list(rec_path.glob("*.m4a")))
        if m4a_count == 0:
            return HTMLResponse(
                f"<div class='err'>No .m4a files found in <code>{rec_path}</code></div>"
            )
        effective_dir = str(rec_path)
    else:
        return HTMLResponse(
            "<div class='err'>Provide a recordings folder path or upload .m4a files.</div>"
        )

    # Persist settings
    _save_config({
        "hf_token": hf_token.strip(),
        "recordings_dir": effective_dir if not m4a_uploaded else recordings_dir,
        "master_script": master_script,
    })

    # Reset job state
    _log = [f"Found {m4a_count} recording(s). Starting pipeline…"]
    _running = True
    _done = False
    _error = None
    _master_script = master_script

    background_tasks.add_task(
        _run_pipeline,
        effective_dir,
        master_script,
        hf_token.strip(),
        bool(m4a_uploaded),
    )

    return HTMLResponse("""
<div id="progress-panel">
  <h2>Pipeline running…</h2>
  <pre id="log-box" class="log-box"></pre>
</div>
<script>startLogStream();</script>
""")


@app.get("/stream")
async def stream_logs(request: Request):
    """SSE endpoint: streams log lines to the browser while a job runs."""

    async def generate() -> AsyncGenerator[str, None]:
        cursor = 0
        try:
            while True:
                if await request.is_disconnected():
                    break

                new_lines = _log[cursor:]
                for line in new_lines:
                    payload = json.dumps({"line": line})
                    yield f"data: {payload}\n\n"
                    cursor += 1

                if not _running and cursor >= len(_log):
                    if _error:
                        payload = json.dumps({"__error__": True, "message": _error})
                    elif _awaiting_review:
                        payload = json.dumps({"__review__": True, "count": len(_unknown_phrases)})
                    else:
                        exports = ROOT / "Exports"
                        outputs = [str(p) for p in exports.glob("*") if p.is_file()] if exports.exists() else []
                        word_coverage = []
                        if WORD_COVERAGE_FILE.exists():
                            try:
                                word_coverage = json.loads(WORD_COVERAGE_FILE.read_text(encoding="utf-8"))
                            except Exception:
                                word_coverage = []
                        payload = json.dumps({
                            "__done__": True,
                            "outputs": outputs,
                            "master_script": _master_script,
                            "word_coverage": word_coverage,
                        })
                    yield f"data: {payload}\n\n"
                    break

                await asyncio.sleep(0.15)
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/download")
async def download_by_path(path: str):
    """Download an export file by absolute path (from SSE __done__ outputs list)."""
    file_path = Path(path)
    # Safety: must be inside ROOT
    try:
        file_path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return HTMLResponse("Access denied.", status_code=403)
    if not file_path.exists():
        return HTMLResponse(f"File not found: {file_path.name}", status_code=404)
    return FileResponse(str(file_path), filename=file_path.name)


@app.get("/download/{filename}")
async def download_by_name(filename: str):
    """Download an export file by name (legacy route)."""
    safe_name = Path(filename).name
    path = ROOT / "Exports" / safe_name
    if not path.exists():
        return HTMLResponse(f"File not ready: {safe_name}", status_code=404)
    return FileResponse(str(path), filename=safe_name)


@app.get("/status")
async def status():
    return {
        "running": _running, "done": _done, "error": _error, "log_lines": len(_log),
        "awaiting_review": _awaiting_review, "review_count": len(_unknown_phrases),
    }


@app.get("/review", response_class=HTMLResponse)
async def review_page(request: Request):
    return templates.TemplateResponse(
        request, "review.html",
        context={"phrases": _unknown_phrases, "awaiting": _awaiting_review},
    )


@app.post("/review/apply", response_class=HTMLResponse)
async def review_apply(
    request: Request,
    phrase_key: str = Form(...),
    corrected_text: str = Form(""),
):
    global _segment_metadata

    entry = _unknown_phrases.pop(phrase_key, None)
    if entry is not None and corrected_text.strip():
        correction = TranscriptCorrection(
            original_tokens=entry["original_tokens"],
            corrected_tokens=corrected_text.split(),
        )
        corrections = upsert_correction(correction, path=str(ROOT / "Data" / "transcript_corrections.pkl"))
        database = _load_pickle(MASTER_DATABASE_FILE)
        affected = find_affected_segments(correction.original_tokens, _segment_metadata)
        _segment_metadata = rebuild_corrected_segments(affected, _segment_metadata, database, corrections)
        _track_affected_recordings(affected)
        with open(SEGMENT_METADATA_FILE, "wb") as f:
            pickle.dump(_segment_metadata, f)

    return templates.TemplateResponse(
        request, "review.html",
        context={"phrases": _unknown_phrases, "awaiting": _awaiting_review},
    )


@app.post("/review/continue", response_class=HTMLResponse)
async def review_continue(background_tasks: BackgroundTasks):
    global _awaiting_review, _running

    _awaiting_review = False
    _running = True
    _emit("")
    _emit(f"Review done ({len(_unknown_phrases)} phrase(s) left uncorrected).")
    background_tasks.add_task(_continue_after_review)
    return HTMLResponse("""
<div id="progress-panel">
  <h2>Pipeline running…</h2>
  <pre id="log-box" class="log-box"></pre>
</div>
<script>startLogStream();</script>
""")


# ── Overlap-compositing panel ───────────────────────────────────────────────

def _default_assignments(
    group: ConflictGroup, alignments: list[SegmentAlignment]
) -> list[ConflictAssignment]:
    """One ConflictAssignment per maximal run of consecutive words in the
    group's span sharing the same highest-confidence covering recording
    (ties broken by recording_file). This is a display default only --
    the editor can override it; it is never written to disk until they
    save."""
    winners: list[str] = []
    for word in range(group.first_word, group.last_word + 1):
        candidates = [
            a for a in alignments
            if is_usable_segment_alignment(a)
            and a.recording_file in group.recording_files
            and a.master_start <= word <= a.master_end
        ]
        winner = max(candidates, key=lambda a: (a.confidence, a.recording_file))
        winners.append(winner.recording_file)

    assignments: list[ConflictAssignment] = []
    run_start = group.first_word
    for index in range(1, len(winners) + 1):
        at_end = index == len(winners)
        if at_end or winners[index] != winners[index - 1]:
            run_end = group.first_word + index - 1
            assignments.append(ConflictAssignment(run_start, run_end, winners[index - 1]))
            run_start = group.first_word + index
    return assignments


def _resolve_assignments(
    group: ConflictGroup, decision: Optional[ConflictDecision], alignments: list[SegmentAlignment]
) -> list[ConflictAssignment]:
    """The saved decision, unless the segment alignment re-ran since it was
    saved and the group's word span no longer matches it (stale) -- then
    the display default, same as an unresolved conflict."""
    if decision is not None:
        try:
            validate_assignments(decision.assignments, group.first_word, group.last_word)
            return list(decision.assignments)
        except ValueError:
            pass
    return _default_assignments(group, alignments)


def _conflict_group_listing(
    groups: list[ConflictGroup], decisions: dict[str, ConflictDecision]
) -> list[dict]:
    rows = [
        {
            "id": g.id,
            "first_word": g.first_word,
            "last_word": g.last_word,
            "recording_files": g.recording_files,
            "resolved": g.id in decisions,
        }
        for g in groups
    ]
    rows.sort(key=lambda row: row["last_word"] - row["first_word"], reverse=True)
    return rows


@app.get("/conflicts", response_class=HTMLResponse)
async def conflicts_list(request: Request):
    alignments = _load_pickle(SEGMENT_ALIGNMENTS_FILE)
    database = _load_pickle(MASTER_DATABASE_FILE)
    groups = group_conflicts(alignments, len(database.master_word_ids))
    decisions = load_conflict_decisions(CONFLICT_DECISIONS_FILE)
    return templates.TemplateResponse(
        request, "conflicts_list.html",
        context={"groups": _conflict_group_listing(groups, decisions)},
    )


def _recording_by_file(recording_file: str):
    if recording_file not in _recordings_by_file:
        for recording in load_all_recordings(str(RAW_RESULTS_DIR)):
            _recordings_by_file[recording.recording_file] = recording
    return _recordings_by_file.get(recording_file)


@app.get("/conflicts/{group_id:path}/preview/{recording_file:path}")
async def conflicts_preview(group_id: str, recording_file: str, background_tasks: BackgroundTasks):
    """Registered before the plain detail route below: both are GET and
    {group_id:path} is greedy, so if the detail route were tried first it
    would swallow this URL's whole /preview/... tail as part of group_id."""
    alignments = _load_pickle(SEGMENT_ALIGNMENTS_FILE)
    database = _load_pickle(MASTER_DATABASE_FILE)
    groups = {g.id: g for g in group_conflicts(alignments, len(database.master_word_ids))}
    group = groups.get(group_id)
    if group is None or recording_file not in group.recording_files:
        return HTMLResponse("No such conflict/recording pair", status_code=404)

    recording = _recording_by_file(recording_file)
    if recording is None:
        return HTMLResponse(f"No raw transcript for {recording_file}", status_code=404)

    segment_alignments = load_by_id(SEGMENT_ALIGNMENTS_FILE, "segment_id")
    debug_alignments = load_by_id(ALIGNMENT_DEBUG_FILE, "segment_id")
    segment_metadata = load_by_id(SEGMENT_METADATA_FILE, "id")
    anchors, _skipped = collect_anchors(recording, segment_alignments, debug_alignments, segment_metadata)

    start = word_time(anchors, group.first_word)
    if start is None:
        return HTMLResponse("No timing available for this recording here", status_code=404)
    end = word_time(anchors, group.last_word + 1)
    if end is None:
        end = recording.duration

    out_path = Path(tempfile.gettempdir()) / f"conflict_preview_{uuid.uuid4().hex}.m4a"
    args = ffmpeg_trim_args(str(ROOT / recording_file), start, end, str(out_path))
    subprocess.run(args, check=True, capture_output=True)
    background_tasks.add_task(out_path.unlink, missing_ok=True)
    return FileResponse(str(out_path), media_type="audio/mp4")


@app.get("/conflicts/{group_id:path}", response_class=HTMLResponse)
async def conflicts_detail(request: Request, group_id: str):
    alignments = _load_pickle(SEGMENT_ALIGNMENTS_FILE)
    database = _load_pickle(MASTER_DATABASE_FILE)
    groups = {g.id: g for g in group_conflicts(alignments, len(database.master_word_ids))}
    group = groups.get(group_id)
    if group is None:
        return HTMLResponse(f"No such conflict: {group_id}", status_code=404)

    decisions = load_conflict_decisions(CONFLICT_DECISIONS_FILE)
    decision = decisions.get(group_id)
    assignments = _resolve_assignments(group, decision, alignments)

    words = [database.id_to_word[wid]
             for wid in database.master_word_ids[group.first_word:group.last_word + 1]]
    word_recording = [None] * len(words)
    for a in assignments:
        for word in range(a.master_first_word, a.master_last_word + 1):
            word_recording[word - group.first_word] = a.recording_file
    word_recording_index = [
        group.recording_files.index(r) if r is not None else None for r in word_recording
    ]

    return templates.TemplateResponse(
        request, "conflicts_detail.html",
        context={
            "group": group, "words": words, "word_recording": word_recording,
            "word_recording_index": word_recording_index,
            "recording_files": group.recording_files,
        },
    )


@app.post("/conflicts/{group_id:path}/save")
async def conflicts_save(request: Request, group_id: str):
    alignments = _load_pickle(SEGMENT_ALIGNMENTS_FILE)
    database = _load_pickle(MASTER_DATABASE_FILE)
    groups = {g.id: g for g in group_conflicts(alignments, len(database.master_word_ids))}
    group = groups.get(group_id)
    if group is None:
        return HTMLResponse(f"No such conflict: {group_id}", status_code=404)

    payload = await request.json()
    try:
        assignments = [
            ConflictAssignment(item["master_first_word"], item["master_last_word"], item["recording_file"])
            for item in payload
        ]
    except (KeyError, TypeError):
        return HTMLResponse("Malformed request body", status_code=400)
    if any(a.recording_file not in group.recording_files for a in assignments):
        return HTMLResponse("An assignment names a recording not in this conflict", status_code=400)

    try:
        save_conflict_decision(
            CONFLICT_DECISIONS_FILE, group_id, group.first_word, group.last_word, assignments
        )
    except ValueError as exc:
        return HTMLResponse(str(exc), status_code=400)
    return {"status": "saved"}


# ── Pipeline execution ─────────────────────────────────────────────────────────

def _emit(msg: str) -> None:
    _log.append(msg)


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _master_window_words(database, alignment, window: int = MASTER_WINDOW) -> list[str]:
    """The master-script words around a segment's aligned span, for display and
    for scoring an unknown phrase's auto-correction candidate against.

    Same "usable" bar the chain-timeline pipeline applies (verified, coherent
    master_start/master_end) -- an unverified or incoherent alignment's
    master_start/master_end would show the wrong script text, same as it
    would have skewed a recording's first_word/last_word before this check.

    database.id_to_word is a DEDUPED VOCABULARY (word id -> string), not the
    master script in order -- the actual per-position sequence is
    database.master_word_ids (one vocab id per script word); master_start/
    master_end are positions into THAT, not into id_to_word directly.
    """
    if alignment is None or not is_usable_segment_alignment(alignment):
        return []
    word_count = len(database.master_word_ids)
    lo = max(0, alignment.master_start - window)
    hi = min(word_count, alignment.master_end + 1 + window)
    return [database.id_to_word[wid] for wid in database.master_word_ids[lo:hi]]


def _track_affected_recordings(affected_segment_ids) -> None:
    """Record which recordings a correction touched, so the post-review
    realignment stage can be scoped to just those instead of every
    recording in the project."""
    by_id = {s.id: s for s in _segment_metadata}
    _affected_recordings.update(
        by_id[sid].recording_file for sid in affected_segment_ids if sid in by_id
    )


def _prepare_review() -> None:
    """After Stage 2: auto-correct what's confidently similar (0.85 match),
    leaving only genuinely uncertain unknown phrases for the review UI."""
    global _unknown_phrases, _awaiting_review, _segment_metadata

    _affected_recordings.clear()

    database = _load_pickle(MASTER_DATABASE_FILE)
    _segment_metadata = _load_pickle(SEGMENT_METADATA_FILE)
    try:
        alignments_by_segment = {a.segment_id: a for a in _load_pickle(SEGMENT_ALIGNMENTS_FILE)}
    except FileNotFoundError:
        alignments_by_segment = {}

    corrections = load_transcript_corrections(path=str(ROOT / "Data" / "transcript_corrections.pkl"))
    phrases = collect_unknown_phrases(_segment_metadata)

    auto_applied = 0
    remaining: dict = {}

    for phrase_key, phrase in phrases.items():
        original_tokens = phrase.occurrences[0].unknown_tokens
        if tuple(t.lower() for t in original_tokens) in corrections:
            continue  # already corrected in an earlier run

        segment_id = phrase.occurrences[0].segment_id
        window_words = _master_window_words(database, alignments_by_segment.get(segment_id))
        best_slice, best_ratio = best_match(original_tokens, window_words)

        if best_ratio >= AUTO_CORRECT_THRESHOLD:
            correction = TranscriptCorrection(original_tokens=original_tokens, corrected_tokens=best_slice)
            corrections = upsert_correction(correction, path=str(ROOT / "Data" / "transcript_corrections.pkl"))
            affected = find_affected_segments(original_tokens, _segment_metadata)
            _segment_metadata = rebuild_corrected_segments(affected, _segment_metadata, database, corrections)
            _track_affected_recordings(affected)
            auto_applied += 1
            continue

        remaining[phrase_key] = {
            "original_tokens": original_tokens,
            "frequency": phrase.frequency,
            "transcript_context": phrase.occurrences[0].transcript_context,
            "master_context": " ".join(window_words) or "(no alignment found for this segment)",
            "suggested_text": " ".join(best_slice) if best_slice else "",
        }

    if auto_applied:
        with open(SEGMENT_METADATA_FILE, "wb") as f:
            pickle.dump(_segment_metadata, f)
        _emit(f"Auto-corrected {auto_applied} unknown phrase(s) (\u226590% match to the aligned script text).")

    _unknown_phrases = remaining
    if remaining:
        _awaiting_review = True
        _emit(f"{len(remaining)} unknown phrase(s) need review before continuing — see the Review panel.")
    else:
        _emit("No unknown phrases need review.")


async def _run_pipeline(
    recordings_dir: str,
    master_script: str,
    hf_token: str,
    files_already_copied: bool = False,
) -> None:
    global _running, _done, _error, _pipeline_python, _pipeline_env

    try:
        rec_path = Path(recordings_dir)
        python = str(ROOT / ".venv" / "Scripts" / "python.exe")

        env = os.environ.copy()
        env["HF_TOKEN"] = hf_token
        env["PYTHONUNBUFFERED"] = "1"  # ensure subprocess stdout isn't buffered
        _pipeline_python, _pipeline_env = python, env

        # ── Set up directory structure ─────────────────────────────────────────
        _emit("Setting up project structure...")
        for d in [
            ROOT / "RECORDINGS",
            ROOT / "Narration",
            ROOT / "Meta" / "Raw_Results",
            ROOT / "Output" / "Transcripts",
            ROOT / "Data",
            ROOT / "Exports",
            ROOT / "Meta" / "Debug",
        ]:
            d.mkdir(parents=True, exist_ok=True)

        # Copy recordings unless files were already written by the upload handler
        dest_dir = ROOT / "RECORDINGS"
        if files_already_copied:
            m4a_files = list(dest_dir.glob("*.m4a"))
            _emit(f"{len(m4a_files)} uploaded recording(s) ready in RECORDINGS/.")
        else:
            m4a_files = list(rec_path.glob("*.m4a"))
            _emit(f"Copying {len(m4a_files)} recording(s) to RECORDINGS/…")
            copied = 0
            for src in m4a_files:
                dst = dest_dir / src.name
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dst)
                    copied += 1
            _emit(f"  {copied} copied, {len(m4a_files) - copied} already present.")

        # Write master script
        _emit("Writing master script to Narration/master_script.txt...")
        (ROOT / "Narration" / "master_script.txt").write_text(
            master_script, encoding="utf-8"
        )

        # ── Run pipeline stages ────────────────────────────────────────────────
        await _run_stage(
            "Stage 1 / 4 — WhisperX transcription",
            [python, "run_alignment.py"],
            env,
        )
        await _run_stage(
            "Stage 2 / 4 — Building alignments",
            [python, "run_all.py"],
            env,
        )

        _prepare_review()
        if _awaiting_review:
            return  # paused; /review/continue resumes with _continue_after_review

        await _finish_pipeline(python, env)

    except Exception as exc:
        _error = str(exc)
        _emit(f"")
        _emit(f"ERROR: {exc}")
        _done = True
    finally:
        _running = False  # not "done" though, if _awaiting_review -- see /stream


async def _finish_pipeline(python: str, env: dict) -> None:
    """Stage 3/4, run either straight after Stage 2 or after a review pause."""
    global _done

    await _run_stage(
        "Stage 3 / 4 — Phase 1 timeline",
        [python, "run_phase1.py"],
        env,
    )
    await _run_stage(
        "Stage 4 / 4 — Chain timeline",
        [python, "run_chain_timeline.py"],
        env,
    )

    _emit("")
    _emit("=" * 60)
    _emit("Pipeline complete.")
    _emit("Export files are ready in Exports/.")
    _done = True


async def _continue_after_review() -> None:
    global _running, _done, _error

    try:
        cmd = [_pipeline_python, "run_build_segment_alignment.py"]
        if _affected_recordings:
            # Scope the realign to only the recordings a correction touched
            # (see _track_affected_recordings) instead of the whole project.
            cmd.append(json.dumps(sorted(_affected_recordings)))
        await _run_stage("Stage 2b / 4 — Realigning after review", cmd, _pipeline_env)
        await _finish_pipeline(_pipeline_python, _pipeline_env)
    except Exception as exc:
        _error = str(exc)
        _emit("")
        _emit(f"ERROR: {exc}")
        _done = True
    finally:
        _running = False


async def _run_stage(label: str, cmd: list[str], env: dict) -> None:
    _emit("")
    _emit("─" * 60)
    _emit(label)
    _emit("─" * 60)

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ROOT),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    async for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line:
            _emit(line)

    await proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{label} exited with code {proc.returncode}")

    _emit(f"✓ {label.split('—')[-1].strip()} complete.")
