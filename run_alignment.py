import whisperx
import gc
import json
import os
import traceback
import torch
from pathlib import Path
from whisperx.diarize import DiarizationPipeline

from utils.io import TRANSCRIPTS_DIR, safe_stem, transcript_path

# -----------------------------
# Configuration
# -----------------------------
MAX_RETRIES = 3     # per-file retry attempts before giving up as a permanent failure

# Load token from environment instead of hardcoding it: either the
# shell (export HF_TOKEN="your_token_here") or a gitignored .env file
# (HF_TOKEN=your_token_here). A value already in the shell wins.
if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))

YOUR_HF_TOKEN = os.environ.get("HF_TOKEN")
if not YOUR_HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN not set. Add HF_TOKEN=your_token_here to .env, or "
        "run: export HF_TOKEN='your_token_here' before running this script."
    )


device = "cuda"
batch_size = 4          # reduce if low on GPU mem
compute_type = "int8"   # change if low on GPU mem (may reduce accuracy)

RECORDINGS_DIR = "RECORDINGS"           # folder containing all input recordings
AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".mp4", ".flac", ".aac"}

# Output directories
transcripts_dir = TRANSCRIPTS_DIR  # one combined transcript file per recording
meta_dir = "Meta"
raw_results_dir = os.path.join(meta_dir, "Raw_Results")  # phase 1 output lives here

os.makedirs(transcripts_dir, exist_ok=True)
os.makedirs(meta_dir, exist_ok=True)
os.makedirs(raw_results_dir, exist_ok=True)

error_log_path = os.path.join(meta_dir, "errors.log")


# -----------------------------
# Helpers
# -----------------------------
def format_timestamp(seconds: float) -> str:
    """Convert seconds -> HH:MM:SS.mmm"""
    total_ms = round(seconds * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def log_gpu_memory(tag):
    if device == "cuda" and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        print(f"[GPU MEM] {tag}: allocated={allocated:.1f}MB reserved={reserved:.1f}MB")


def log_error(context, error_text):
    with open(error_log_path, "a", encoding="utf-8") as f:
        f.write(f"\n=== {context} ===\n{error_text}\n")


def raw_result_path(audio_file: str) -> str:
    """One JSON per recording, named after its stem. Assumes unique stems
    within RECORDINGS_DIR (true for a flat, non-recursive folder)."""
    return os.path.join(raw_results_dir, f"{safe_stem(audio_file)}.json")


# -----------------------------
# Collect all recordings in the folder
# -----------------------------
audio_files = sorted(
    str(f) for f in Path(RECORDINGS_DIR).iterdir()
    if f.suffix.lower() in AUDIO_EXTENSIONS
)

if not audio_files:
    raise RuntimeError(f"No audio files found in '{RECORDINGS_DIR}'.")

print(f"Found {len(audio_files)} recordings to process.")


# ============================================================
# PHASE 1: Transcribe + Align + Diarize every recording,
#          saving full results to disk before any slicing happens.
# ============================================================
print("\n" + "=" * 60)
print("PHASE 1: Transcription + Alignment + Diarization")
print("=" * 60)

model_dir = "Models_Transcribe"
model = whisperx.load_model(
    "medium",
    device,
    compute_type=compute_type,
    download_root=model_dir
)

align_model_cache = {}


def get_align_model(language_code):
    if language_code not in align_model_cache:
        print(f"Loading alignment model for language '{language_code}'...")
        model_a, metadata = whisperx.load_align_model(
            language_code=language_code, device=device
        )
        align_model_cache[language_code] = (model_a, metadata)
    return align_model_cache[language_code]


diarize_model = DiarizationPipeline(token=YOUR_HF_TOKEN, device=device)

# Self-healing cleanup: remove any existing raw result files that are empty
# or not valid JSON (e.g. left over from an interrupted/failed prior run),
# so the resume check below doesn't mistake them for completed work.
for existing in Path(raw_results_dir).glob("*.json"):
    try:
        with open(existing, "r", encoding="utf-8") as f:
            json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"[cleanup] Removing invalid raw result file: {existing}")
        existing.unlink()

phase1_failed = []

for audio_file in audio_files:
    out_path = raw_result_path(audio_file)

    # Resume-safe: skip files already transcribed+diarized in a prior run
    if os.path.exists(out_path):
        print(f"[skip] Already have raw results for: {audio_file}")
        continue

    print(f"\n=== Transcribing/Diarizing: {audio_file} ===")

    succeeded = False

    for attempt in range(1, MAX_RETRIES + 1):
        log_gpu_memory(f"before {audio_file} (attempt {attempt}/{MAX_RETRIES})")

        try:
            audio = whisperx.load_audio(audio_file)

            result = model.transcribe(audio, batch_size=batch_size)
            detected_language = result["language"]  # capture BEFORE result gets overwritten below

            model_a, metadata = get_align_model(detected_language)
            result = whisperx.align(
                result["segments"],
                model_a,
                metadata,
                audio,
                device,
                return_char_alignments=False,
            )

            diarize_segments = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)

            # Save the full per-file result to disk. This is what makes phase 2
            # independent of the GPU models — everything phase 2 needs is here.
            # Written atomically (temp file + rename) so a crash mid-write can
            # never leave a corrupt/empty file behind under the final name —
            # otherwise the phase-1 resume check would mistake it for "done".
            payload = {"audio_file": audio_file, "language": detected_language,
                       "segments": result["segments"]}
            tmp_path = out_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, out_path)

            print(f"Saved raw result -> {out_path}")
            succeeded = True

        except Exception as e:
            error_text = traceback.format_exc()
            print(f"!!! Attempt {attempt}/{MAX_RETRIES} FAILED on '{audio_file}': {e}")
            log_error(f"Phase 1 failure (attempt {attempt}/{MAX_RETRIES}): {audio_file}", error_text)

        finally:
            # Release this file's tensors regardless of success/failure,
            # otherwise GPU memory builds up across iterations/attempts.
            for name in ("audio", "result", "diarize_segments"):
                if name in locals():
                    del locals()[name]
            gc.collect()
            torch.cuda.empty_cache()
            log_gpu_memory(f"after {audio_file} (attempt {attempt}/{MAX_RETRIES})")

        if succeeded:
            break

    if not succeeded:
        print(f"!!! GIVING UP on '{audio_file}' after {MAX_RETRIES} attempts.")
        log_error(f"Phase 1 PERMANENT FAILURE after {MAX_RETRIES} attempts", audio_file)
        phase1_failed.append(audio_file)

# Fully unload GPU models before phase 2 — slicing is pure ffmpeg/CPU work
# and doesn't need any of this in memory.
del model
for model_a, _ in align_model_cache.values():
    del model_a
del diarize_model
gc.collect()
torch.cuda.empty_cache()

print(f"\nPhase 1 done. {len(audio_files) - len(phase1_failed)}/{len(audio_files)} "
      f"recordings transcribed+diarized successfully.")
if phase1_failed:
    print(f"{len(phase1_failed)} file(s) failed phase 1 (see {error_log_path}):")
    for f in phase1_failed:
        print(f"  - {f}")


# ============================================================
# PHASE 2: Write one combined transcript per recording
#          (timestamps + speaker labels), reading purely from the
#          saved raw results — no GPU, no audio slicing.
# ============================================================
print("\n" + "=" * 60)
print("PHASE 2: Writing combined transcripts")
print("=" * 60)

# Explicit completion manifest for phase 2 resume tracking. Only updated
# once a recording's transcript is fully written, so it stays a reliable
# "already done" signal even across reruns.
completed_manifest_path = os.path.join(meta_dir, "phase2_completed.json")
if os.path.exists(completed_manifest_path):
    with open(completed_manifest_path, "r", encoding="utf-8") as f:
        completed_sources = set(json.load(f))
else:
    completed_sources = set()


def mark_source_completed(audio_file):
    completed_sources.add(audio_file)
    with open(completed_manifest_path, "w", encoding="utf-8") as f:
        json.dump(sorted(completed_sources), f, indent=2, ensure_ascii=False)


# Lightweight overall manifest: one entry per recording (not per segment).
recordings_index_path = os.path.join(meta_dir, "recordings_index.json")
if os.path.exists(recordings_index_path):
    with open(recordings_index_path, "r", encoding="utf-8") as f:
        recordings_index = json.load(f)
else:
    recordings_index = []

raw_result_files = sorted(Path(raw_results_dir).glob("*.json"))
phase2_failed = []

for raw_path in raw_result_files:
    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as e:
        print(f"!!! Skipping corrupt raw result file '{raw_path}': {e}")
        log_error(f"Corrupt raw result file: {raw_path}", traceback.format_exc())
        phase2_failed.append(str(raw_path))
        continue

    audio_file = raw["audio_file"]

    if audio_file in completed_sources:
        print(f"[skip] Already have transcript for: {audio_file}")
        continue

    print(f"\n=== Writing transcript: {audio_file} ===")

    try:
        out_txt_path = transcript_path(audio_file)
        lines = [
            f"Recording: {audio_file}",
            f"Language: {raw.get('language', 'unknown')}",
            "",
        ]

        for segment in raw["segments"]:
            start_ts = format_timestamp(segment["start"])
            end_ts = format_timestamp(segment["end"])
            speaker = segment.get("speaker", "UNKNOWN")
            text = segment["text"].strip()
            lines.append(f"[{start_ts} - {end_ts}] {speaker}: {text}")

        with open(out_txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        recordings_index.append({
            "source_file": audio_file,
            "transcript_file": out_txt_path,
            "language": raw.get("language", "unknown"),
            "segment_count": len(raw["segments"]),
        })
        with open(recordings_index_path, "w", encoding="utf-8") as f:
            json.dump(recordings_index, f, indent=2, ensure_ascii=False)

        print(f"Wrote transcript -> {out_txt_path}")
        mark_source_completed(audio_file)

    except Exception as e:
        error_text = traceback.format_exc()
        print(f"!!! FAILED writing transcript for '{audio_file}': {e}")
        log_error(f"Phase 2 failure: {audio_file}", error_text)
        phase2_failed.append(audio_file)
        continue

print(f"\nDone. {len(raw_result_files) - len(phase2_failed)}/{len(raw_result_files)} "
      f"transcripts written to '{transcripts_dir}'.")
print(f"Recordings index: {recordings_index_path}")

if phase1_failed or phase2_failed:
    print(f"\nSome files had issues — see {error_log_path} for details:")
    if phase1_failed:
        print(f"  Phase 1 (transcribe/diarize) failed on: {phase1_failed}")
    if phase2_failed:
        print(f"  Phase 2 (transcript writing) failed on: {phase2_failed}")