"""
ProjectPaths: the directories and files one pipeline run reads from and
writes to.

Added for icm/roadmap/01_web-ui Layer 1. The web layer runs the pipeline
against a different directory per project, so run_phase1.run() and
run_chain_timeline.run()/load_data() need an explicit root instead of the
module-level path constants hardcoded in run_phase1.py,
run_chain_timeline.py and utils/phase1_inputs.py.

default() reproduces those constants' current values exactly, so every
existing call (CLI, tests, tools/) that passes no `paths` argument is
unaffected (icm/pipeline/CONTEXT.md: do not break the existing path).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    recordings_dir: Path
    raw_results_dir: Path
    data_dir: Path
    exports_dir: Path
    debug_dir: Path

    @classmethod
    def default(cls, root: Union[Path, str] = ".") -> "ProjectPaths":
        root = Path(root)
        return cls(
            root=root,
            recordings_dir=root / "RECORDINGS",
            raw_results_dir=root / "Meta" / "Raw_Results",
            data_dir=root / "Data",
            exports_dir=root / "Exports",
            debug_dir=root / "Meta" / "Debug",
        )

    @property
    def segment_alignments_path(self) -> Path:
        return self.data_dir / "segment_alignments.pkl"

    @property
    def segment_metadata_path(self) -> Path:
        return self.data_dir / "segment_metadata.pkl"

    @property
    def alignments_path(self) -> Path:
        return self.data_dir / "alignment_debug.pkl"

    @property
    def master_database_path(self) -> Path:
        return self.data_dir / "master_database.pkl"
