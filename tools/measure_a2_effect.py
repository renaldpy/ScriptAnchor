"""
Measure the effect of the A2 boundary fix (refine_boundary returns the first
and last MATCH) without touching Data/, Meta/ or Exports/.

refine_boundary is a pure function of the saved traceback, so the corrected
ranges are computed from Data/alignment_debug.pkl and Phase 1 is run twice in
memory: with the stored SegmentAlignments and with patched copies.

USAGE: python tools/measure_a2_effect.py [output.md]
Writes only the given markdown path; prints the report otherwise.
"""

import dataclasses
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGE_EPSILON = 0.001
TOP_N = 10


def _load(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _coverage(segments, word_count):
    covered = set()
    for s in segments:
        covered.update(range(s.master_start, s.master_end + 1))
    return len({i for i in covered if 0 <= i < word_count})


def _name(path):
    return Path(path.replace("\\", "/")).name


def _run(recordings, segments, alignments, metadata):
    from engine.phase1_timeline import RecordingInput, build_phase1_timeline
    from engine.recording_alignment_builder import build_all_recording_alignments
    from engine.recording_placement import collect_anchors
    from utils.io import transcript_path

    seg_by_id = {s.segment_id: s for s in segments}
    rec_aligns = {
        a.recording_file: a
        for a in build_all_recording_alignments(recordings, list(segments))
    }
    inputs = []
    for recording in recordings:
        anchors, _ = collect_anchors(recording, seg_by_id, alignments, metadata)
        inputs.append(RecordingInput(
            recording=recording,
            recording_alignment=rec_aligns.get(recording.recording_file),
            anchors=tuple(anchors),
            transcript_file=transcript_path(recording.recording_file),
        ))
    return build_phase1_timeline(inputs)


def _tracks(timeline):
    return {
        _name(c.recording_file): i
        for i, t in enumerate(timeline.plan.tracks) for c in t.clips
    }


def _timeline_end(timeline):
    return max(
        (c.timeline_end for t in timeline.plan.tracks for c in t.clips),
        default=0.0,
    )


def measure():
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import run_phase1 as rp
    from engine.boundry_refinment import refine_boundary
    from engine.recording_loader import load_all_recordings

    segments = _load(rp.SEGMENT_ALIGNMENTS_PATH)
    alignments = {a.segment_id: a for a in _load(rp.ALIGNMENTS_PATH)}
    metadata = {m.id: m for m in _load(rp.SEGMENT_METADATA_PATH)}
    word_count = _load("Data/master_database.pkl").word_count

    patched = []
    for s in segments:
        a = alignments.get(s.segment_id)
        if a is None:
            patched.append(s)
            continue
        start, end = refine_boundary(a, None, None)
        patched.append(dataclasses.replace(s, master_start=start, master_end=end))
    changed = sum(
        (o.master_start, o.master_end) != (n.master_start, n.master_end)
        for o, n in zip(segments, patched)
    )

    recordings = load_all_recordings(str(rp.RAW_RESULTS_DIR))
    return {
        "n_segments": len(segments), "changed": changed, "word_count": word_count,
        "cov_before": _coverage(segments, word_count),
        "cov_after": _coverage(patched, word_count),
        "before": _run(recordings, segments, alignments, metadata),
        "after": _run(recordings, patched, alignments, metadata),
    }


def render(m):
    b, a = m["before"], m["after"]
    pb = {_name(p.recording_file): p for p in b.placements}
    pa = {_name(p.recording_file): p for p in a.placements}
    common = sorted(set(pb) & set(pa))
    tb, ta = _tracks(b), _tracks(a)
    rows = [
        (n, pa[n].timeline_start - pb[n].timeline_start,
         pb[n].timeline_start, pa[n].timeline_start)
        for n in common
    ]
    moved = [r for r in rows if abs(r[1]) > CHANGE_EPSILON]
    track_changed = [n for n in set(tb) | set(ta) if tb.get(n) != ta.get(n)]
    span_changed = [
        n for n in common
        if (pb[n].master_first_word, pb[n].master_last_word)
        != (pa[n].master_first_word, pa[n].master_last_word)
    ]
    max_change = max((abs(r[1]) for r in rows), default=0.0)
    wc = m["word_count"]

    L = ["# A2 effect: boundary fix measured on saved data", "", "## Method", ""]
    L.append(
        "`refine_boundary` is a pure function of a saved traceback, so nothing was "
        "re-matched and nothing under Data/, Meta/ or Exports/ was written. The fixed "
        "function was applied in memory to every Alignment in `Data/alignment_debug.pkl`, "
        "and patched copies of the SegmentAlignments (new master_start/master_end) were "
        "made with `dataclasses.replace`. Phase 1 (`build_all_recording_alignments`, "
        "`collect_anchors`, `build_phase1_timeline`) was then run in memory twice, with "
        "the stored and the patched segment alignments. Script: `tools/measure_a2_effect.py`."
    )
    L += ["", "## Segment ranges and word coverage", ""]
    L.append(f"- Segments whose range changes: {m['changed']} of {m['n_segments']}")
    L.append(f"- Master words covered by a segment interval, before: {m['cov_before']} / {wc} ({100 * m['cov_before'] / wc:.1f}%)")
    L.append(f"- Master words covered by a segment interval, after: {m['cov_after']} / {wc} ({100 * m['cov_after'] / wc:.1f}%)")
    L += ["", "## Placement differences (Phase 1, in memory)", ""]
    L.append(f"- Placed recordings: before {len(b.placements)}, after {len(a.placements)}; unmatched: before {len(b.unmatched)}, after {len(a.unmatched)}")
    L.append(f"- Recordings whose start moves by more than {CHANGE_EPSILON} s: {len(moved)} of {len(common)}")
    L.append(f"- Max start change: {max_change:.3f} s")
    L.append(f"- Recordings that change track: {len(track_changed)}")
    L.append(f"- Recordings whose master_first_word/master_last_word change: {len(span_changed)}")
    rb, ra = b.speaking_rate, a.speaking_rate
    if rb and ra:
        L.append(f"- Speaking rate (words/s): before {rb.words_per_second:.4f}, after {ra.words_per_second:.4f}")
    else:
        L.append("- Speaking rate: not measured in one of the runs")
    L.append(f"- Track count: before {len(b.plan.tracks)}, after {len(a.plan.tracks)}")
    L.append(f"- Timeline end (s): before {_timeline_end(b):.3f}, after {_timeline_end(a):.3f}")
    L += ["", f"### {TOP_N} largest start changes", ""]
    L.append("| Recording | Start before (s) | Start after (s) | Change (s) |")
    L.append("|---|---|---|---|")
    for n, d, s0, s1 in sorted(rows, key=lambda r: -abs(r[1]))[:TOP_N]:
        L.append(f"| {n} | {s0:.3f} | {s1:.3f} | {d:+.3f} |")
    L += ["", "## Would run_phase1.py output differ from the October 23 baseline?", ""]
    if moved or track_changed:
        L.append(
            f"Yes, if A2 were applied and the segment alignments rebuilt: {len(moved)} "
            f"recording start(s) would move (max {max_change:.3f} s), {len(track_changed)} "
            f"would change track, {len(span_changed)} would change master extent."
        )
    else:
        L.append(
            "No for placement timing: no start time or track changes, so the clip "
            "positions in the exports (OTIO/XMEML) and the speaking rate would be identical "
            "in this in-memory comparison. The master extent (master_first_word/"
            f"master_last_word) of {len(span_changed)} recording(s) differs, and it is "
            "written into the Phase 1 .otio clip metadata (whisperx_alignment."
            f"master_first_word/master_last_word), so the metadata of those "
            f"{len(span_changed)} clip(s) WOULD change after a matcher re-run. Today's "
            "outputs are unaffected because the pickles were not rebuilt."
        )
    L.append(
        "Unverified: a real rebuild with the matcher (assumed to leave tracebacks "
        "unchanged, since refine_boundary runs after alignment), and the bytes of the "
        "regenerated export files."
    )
    return "\n".join(L) + "\n"


def main():
    text = render(measure())
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
