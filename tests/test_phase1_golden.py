"""
Golden regression test: the current run_phase1 output (clip placement and
speaking rate) must stay identical to the frozen baseline. Needs the local
Data/ and Meta/ inputs; skips when they are absent.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tests" / "golden" / "phase1_baseline.json"
REQUIRED_INPUTS = [
    ROOT / "Data" / "segment_alignments.pkl",
    ROOT / "Data" / "segment_metadata.pkl",
    ROOT / "Data" / "alignment_debug.pkl",
    ROOT / "Meta" / "Raw_Results",
]


def test_current_phase1_output_matches_baseline():
    missing = [str(p) for p in REQUIRED_INPUTS if not p.exists()]
    if missing:
        pytest.skip(f"golden inputs not available locally: {missing}")

    from tools.capture_phase1_baseline import run_phase1_in_memory

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert run_phase1_in_memory() == baseline["clips"]
