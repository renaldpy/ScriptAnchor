from engine.conflict_groups import group_conflicts
from utils.models import SegmentAlignment


def test_group_conflicts_merges_consecutive_overlapping_words():
    alignments = [
        SegmentAlignment(segment_id=1, recording_file="RECORDINGS/A.m4a",
                          master_start=10, master_end=15, confidence=0.9,
                          candidate_count=1, verified=True, best_candidate=0, word_count=6),
        SegmentAlignment(segment_id=2, recording_file="RECORDINGS/B.m4a",
                          master_start=12, master_end=20, confidence=0.7,
                          candidate_count=1, verified=True, best_candidate=0, word_count=9),
    ]
    groups = group_conflicts(alignments, master_word_count=25)
    assert len(groups) == 1
    group = groups[0]
    assert (group.first_word, group.last_word) == (12, 15)
    assert group.recording_files == ("RECORDINGS/A.m4a", "RECORDINGS/B.m4a")
    assert group.id == '12:["RECORDINGS/A.m4a", "RECORDINGS/B.m4a"]'


def test_group_conflicts_ignores_single_coverage_words():
    alignments = [
        SegmentAlignment(segment_id=1, recording_file="RECORDINGS/A.m4a",
                          master_start=0, master_end=5, confidence=0.9,
                          candidate_count=1, verified=True, best_candidate=0, word_count=6),
    ]
    assert group_conflicts(alignments, master_word_count=10) == []
