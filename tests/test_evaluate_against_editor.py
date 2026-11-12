"""Tests for tools/evaluate_against_editor.py (Task 16).

Pure parts use hand-built fixtures with known answers. Real-data tests need
the editor's .drt files and the pipeline data and skip when either is absent.
The .drt files are found in the directory named by the environment variable
WHISPERX_DRT_DIR (PROJECT_VOICELINES_TEST.drt and PROJECT_VOICELINES_FINAL.drt).
"""

import os
from pathlib import Path

import pytest

from engine.timeline_rules import RecordingFacts, RuleScores, ScoredClip
from tools import evaluate_against_editor as ev
from utils.drt_reader import EditorClip

ROOT = Path(__file__).resolve().parent.parent
DRT_DIR_ENV = "WHISPERX_DRT_DIR"
TEST_NAME = "PROJECT_VOICELINES_TEST.drt"
FINAL_NAME = "PROJECT_VOICELINES_FINAL.drt"
PIPELINE_INPUTS = [
    ROOT / "Data" / "segment_alignments.pkl",
    ROOT / "Data" / "segment_metadata.pkl",
    ROOT / "Data" / "alignment_debug.pkl",
    ROOT / "Data" / "master_database.pkl",
    ROOT / "Meta" / "Raw_Results",
]
GUARDED_FILES = [
    ROOT / "Exports" / "Master_Aligned_Audio.otio",
    ROOT / "Exports" / "Master_Aligned_Audio_Premiere.xml",
    ROOT / "Exports" / "Chain_Aligned_Audio.otio",
    ROOT / "Meta" / "Debug" / "phase1_report.txt",
    ROOT / "Meta" / "Debug" / "chain_report.txt",
    ROOT / "Data" / "segment_alignments.pkl",
    ROOT / "Data" / "segment_metadata.pkl",
    ROOT / "Data" / "alignment_debug.pkl",
    ROOT / "Data" / "master_database.pkl",
]


def _facts(first, last, words=(), speech=(0.0, 0.0), duration=10.0):
    anchors = {w: t for w, t in words}
    return RecordingFacts(first, last, anchors, speech[0], speech[1], duration)


# ------------------------------------------------------------ mapping


def test_editor_clips_map_by_bare_name_and_unmatched_are_reported():
    editor = [
        EditorClip("New Recording 1.m4a", 2, 1.5, 3.0),
        EditorClip("Stray.m4a", 1, 0.0, 1.0),
    ]
    mapped = ev.map_editor_clips(editor, ["RECORDINGS\\New Recording 1.m4a"])
    assert mapped.clips == (
        ev.TimelineClip("RECORDINGS\\New Recording 1.m4a", 1.5, 4.5, 2),
    )
    assert mapped.unmatched == ("Stray.m4a",)
    assert ev.to_scored(mapped.clips) == (
        ScoredClip("RECORDINGS\\New Recording 1.m4a", 1.5, 4.5, False),
    )


# ------------------------------------------------------------ stacked takes


def test_stacked_pairs_need_script_and_timeline_overlap():
    facts = {
        "a": _facts(0, 10), "b": _facts(5, 15),
        "c": _facts(8, 12), "d": _facts(20, 30), "e": _facts(None, None),
    }
    clips = [
        ev.TimelineClip("a", 0.0, 10.0, 1),
        ev.TimelineClip("b", 2.0, 12.0, 2),     # script + time overlap with a
        ev.TimelineClip("c", 20.0, 25.0, 1),    # script overlaps a/b, time does not
        ev.TimelineClip("d", 3.0, 8.0, 3),      # time overlaps, script does not
        ev.TimelineClip("e", 0.0, 10.0, 4),     # no script range: skipped
        ev.TimelineClip("b", 0.0, 1.0, 5, is_unknown=True),
    ]
    pairs = ev.stacked_pairs(clips, facts)
    assert [(x.recording_file, y.recording_file) for x, y in pairs] == [("a", "b")]


def test_track_order_fractions_on_known_pairs():
    def c(name, start, track):
        return ev.TimelineClip(name, start, start + 5.0, track)

    ranks = {"A": 0, "B": 1, "C": 1, "D": 0, "E": 0, "F": 1, "G": 0, "H": 1,
             "I": 0, "J": 2, "K": 0, "L": 1, "M": 0, "N": 1}
    pairs = [
        (c("A", 0, 1), c("B", 1, 2)),   # lower track: rank yes, earlier yes
        (c("C", 0, 1), c("D", 1, 2)),   # rank no, earlier yes
        (c("E", 1, 1), c("F", 0, 2)),   # rank yes, earlier no
        (c("G", 0, 2), c("H", 1, 1)),   # lower track is H: rank no, earlier no
        (c("I", 0, 1), c("J", 2, 3)),   # rank yes, earlier yes
        (c("K", 3, 1), c("L", 1, 2)),   # rank yes, earlier no
        (c("M", 0, 1), c("N", 0, 1)),   # same track: not counted
    ]
    stats = ev.track_order_stats(pairs, ranks)
    assert stats.pairs == 6 and stats.same_track == 1
    assert stats.lower_rank == 4
    assert stats.earlier_start == 3
    assert stats.both == 2
    assert stats.start_ties == 0
    assert stats.fraction("lower_rank") == pytest.approx(4 / 6)


def test_track_order_counts_start_ties():
    pairs = [(ev.TimelineClip("A", 0, 5, 1), ev.TimelineClip("B", 0, 5, 2))]
    stats = ev.track_order_stats(pairs, {"A": 1, "B": 0})
    assert stats.start_ties == 1 and stats.earlier_start == 0 and stats.lower_rank == 0
    assert stats.start_rule == 0


def test_start_rule_uses_rank_for_exact_ties():
    pairs = [(ev.TimelineClip("A", 0, 5, 1), ev.TimelineClip("B", 0, 5, 2))]
    stats = ev.track_order_stats(pairs, {"A": 0, "B": 1})
    assert stats.start_ties == 1 and stats.earlier_start == 0
    assert stats.start_rule == 1


def test_stack_groups_count_connected_pairs():
    def c(name):
        return ev.TimelineClip(name, 0, 1, 1)
    pairs = [(c("a"), c("b")), (c("b"), c("c")), (c("d"), c("e"))]
    assert ev.stack_groups(pairs) == 2
    assert ev.stack_groups([]) == 0


# ------------------------------------------------------------ joins


def test_join_gaps_and_shares():
    facts = {
        "a": _facts(0, 5, [(0, 1.0)], speech=(1.0, 9.0), duration=10.0),
        "b": _facts(6, 10, [(6, 1.0)], speech=(1.0, 9.0), duration=10.0),
        "c": _facts(11, 15, [(11, 0.5)], speech=(0.5, 9.0), duration=10.0),
    }
    clips = [ScoredClip("a", 0.0, 10.0), ScoredClip("b", 10.0, 20.0),
             ScoredClip("c", 25.0, 35.0)]
    gaps = ev.join_gaps(clips, facts)
    assert [(g.recording_file, g.predecessor) for g in gaps] == [("b", "a"), ("c", "b")]
    assert [g.file_gap for g in gaps] == pytest.approx([0.0, 5.0])
    assert [g.speech_gap for g in gaps] == pytest.approx([2.0, 6.5])
    shares = ev.join_shares(gaps, pauses=(0.5, 2.0), tolerance=0.5)
    assert shares.butt == 1 and shares.total == 2
    assert shares.tightened == {0.5: 0, 2.0: 1}


def test_butt_share_counts_gaps_up_to_the_tolerance_in_both_directions():
    gaps = [ev.JoinGap(n, "p", fg, None)
            for n, fg in [("exact", 0.0), ("late", 0.4), ("early", -0.5),
                          ("just_out", 0.55), ("far", -3.0)]]
    shares = ev.join_shares(gaps, pauses=(0.5,), tolerance=0.5)
    assert shares.butt == 3 and shares.total == 5


def test_off_time_joins_are_explained_by_category():
    def g(name, file_gap, speech):
        return ev.JoinGap(name, "p", file_gap, speech)
    gaps = [
        g("near", -0.58, 1.2),          # misses the tolerance by 0.08 s
        g("pause", -1.71, 0.4),         # fits 0.25 and 0.5 s pauses
        g("far", 206.96, 210.0),        # parked far away
        g("neither", 2.33, 5.6),        # fits nothing
        g("nospeech", 1.5, None),       # no speech gap: neither
    ]
    cats = [ev.explain_join(x, pauses=(0.25, 0.5, 3.0), tolerance=0.5) for x in gaps]
    assert cats == [
        ev.NEAR_BUTT, "fits a pause of 0.25, 0.5 s", ev.FAR_JOIN, ev.NEITHER, ev.NEITHER,
    ]


def test_length_mismatches_split_trims_from_small_differences():
    facts = {"a": _facts(0, 1, duration=22.101), "b": _facts(2, 3, duration=6.571),
             "c": _facts(4, 5, duration=5.0)}
    clips = [ScoredClip("a", 0.0, 19.542), ScoredClip("b", 0.0, 6.5),
             ScoredClip("c", 0.0, 5.0)]
    found = ev.length_mismatches(clips, facts)
    trims, small = ev.split_trims(found)
    assert [n for n, *_ in trims] == ["a"]
    assert [n for n, *_ in small] == ["b"]


def test_rerun_command_uses_the_given_paths():
    lines = ev.rerun_section(["--test", "X/t.drt", "--final", "Y/f.drt",
                              "--out", "Z/e.md"])
    text = " ".join(lines)
    assert "--test X/t.drt --final Y/f.drt --out Z/e.md" in text


def test_rerun_args_use_placeholders_when_asked():
    args = ev.rerun_args(Path("D:/x/t.drt"), Path("D:/x/f.drt"), Path("docs/e.md"),
                         placeholders=True)
    assert args == ["--test", "<path to PROJECT_VOICELINES_TEST.drt>",
                    "--final", "<path to PROJECT_VOICELINES_FINAL.drt>",
                    "--out", "docs/e.md"]
    plain = ev.rerun_args(Path("D:/x/t.drt"), Path("D:/x/f.drt"), None)
    assert plain == ["--test", "D:/x/t.drt", "--final", "D:/x/f.drt"]
    text = " ".join(ev.rerun_section(args))
    assert "--test <path to PROJECT_VOICELINES_TEST.drt> --final" in text


@pytest.mark.parametrize("argv", [[], ["--test", "a.drt"], ["--final", "b.drt"]])
def test_test_and_final_are_required(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        ev.main(argv)
    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err


def test_no_personal_default_paths():
    assert not hasattr(ev, "DEFAULT_TEST") and not hasattr(ev, "DEFAULT_FINAL")


def test_percentile_and_deciles():
    values = [float(v) for v in range(11)]
    assert ev.percentile(values, 50) == pytest.approx(5.0)
    assert ev.percentile([0.25, 0.25, 0.25, 1.75], 90) == pytest.approx(1.3)
    assert ev.deciles(values) == pytest.approx([float(v) for v in range(1, 10)])


# ------------------------------------------------------------ structure


def test_start_difference_removes_median_offset():
    a = {"x": 0.0, "y": 10.0, "z": 20.0, "w": 30.0}
    b = {"x": 5.0, "y": 15.0, "z": 25.5, "w": 37.0, "only_b": 1.0}
    stats = ev.start_difference_stats(a, b)
    assert stats.common == 4
    assert stats.median_offset == pytest.approx(5.25)
    assert stats.median == pytest.approx(0.25)
    assert stats.p90 == pytest.approx(1.3)
    assert stats.max == pytest.approx(1.75)
    assert stats.within == {0.5: 3, 2.0: 4, 5.0: 4}
    assert stats.outliers[0] == ("w", 30.0, 37.0, pytest.approx(1.75))
    assert stats.raw_median == pytest.approx(5.25)
    assert stats.raw_within == {0.5: 0, 2.0: 0, 5.0: 2}
    assert stats.histogram == ((5.0, 2), (5.5, 1), (6.0, 0), (6.5, 0), (7.0, 1))
    assert stats.groups == 2
    assert stats.group_runs == 2


# ------------------------------------------------------------ guard warnings


def test_guard_warnings_are_parsed():
    warnings = [
        "R\\225.m4a: moved 2.961 s later to avoid speech of R\\218.m4a, R\\219.m4a "
        "(take, its shared-word alignment was given up)",
        "R\\262.m4a: unknown, no usable anchors (no shared-word evidence)",
        "R\\300.m4a: moved 0.100 s later to avoid speech of R\\299.m4a (join)",
    ]
    moves = ev.guard_moves(warnings)
    assert moves == (
        ev.GuardMove("225.m4a", 2.961, ("218.m4a", "219.m4a"), True),
        ev.GuardMove("300.m4a", 0.1, ("299.m4a",), False),
    )


# ------------------------------------------------------------ rendering


def test_rule_table_markdown():
    s = RuleScores(67, 67, 2, 30, 40, 10, 20, True, 1)
    t = RuleScores(134, 0, 3, 100, 120, 30, 50, False, 4)
    text = ev.render_rule_table({"TEST": s, "FINAL": t})
    lines = text.splitlines()
    assert lines[0].startswith("| Rule") and "TEST" in lines[0] and "FINAL" in lines[0]
    assert "| unaccounted | 67 | 0 |" in text
    assert "| takes aligned | 30 / 40 | 100 / 120 |" in text
    assert "| whole files | yes | no |" in text


# ------------------------------------------------------------ real data


def _need_real_data() -> tuple[Path, Path]:
    folder = os.environ.get(DRT_DIR_ENV)
    if not folder:
        pytest.skip(f"set {DRT_DIR_ENV} to the folder holding {TEST_NAME} and "
                    f"{FINAL_NAME} to run the editor-file tests")
    test_drt, final_drt = Path(folder) / TEST_NAME, Path(folder) / FINAL_NAME
    missing = [str(p) for p in [test_drt, final_drt, *PIPELINE_INPUTS] if not p.exists()]
    if missing:
        pytest.skip(f"editor .drt files or pipeline data not available: {missing}")
    return test_drt, final_drt


@pytest.fixture(scope="module")
def evaluation():
    test_drt, final_drt = _need_real_data()
    previous = os.getcwd()
    os.chdir(ROOT)
    try:
        return ev.evaluate(test_drt, final_drt)
    finally:
        os.chdir(previous)


def test_rule_scores_for_test_and_final_files(evaluation):
    scores = evaluation.scores
    for key in ("TEST", "FINAL", "new"):
        assert isinstance(scores[key], RuleScores)
    assert scores["FINAL"].placed_or_listed == 134
    assert scores["FINAL"].unaccounted == 0
    assert scores["TEST"].unaccounted == 134 - 67
    assert scores["new"].placed_or_listed == 134
    assert scores["new"].unaccounted == 0
    assert evaluation.unmatched == {"TEST": (), "FINAL": ()}
    assert evaluation.joins["FINAL"].total == scores["FINAL"].joins_total
    assert evaluation.joins["new"].total == scores["new"].joins_total
    for key in ("TEST", "FINAL", "new"):
        assert len(evaluation.order_breaks[key]) == scores[key].script_order_breaks


def test_evaluation_does_not_write_outside_the_given_paths(tmp_path, monkeypatch):
    test_drt, final_drt = _need_real_data()
    monkeypatch.chdir(ROOT)

    def stamp():
        return {p: (p.stat().st_mtime_ns, p.stat().st_size)
                for p in GUARDED_FILES if p.exists()}

    before = stamp()
    out = tmp_path / "evaluation.md"
    code = ev.main(["--test", str(test_drt), "--final", str(final_drt), "--out", str(out)])
    assert code == 0
    assert stamp() == before
    assert out.read_text(encoding="utf-8").startswith("# ")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["evaluation.md"]
