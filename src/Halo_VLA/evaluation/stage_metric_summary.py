"""Immutable summary record for one verified Nimbus smoke-run stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StageMetricSummary:
    """Parsed convergence, GPU utilization, and visualization status for one stage."""

    stage: str
    output_dir: Path
    passed: bool
    summary_line: str
    gpu_line: str
    artifacts: tuple[Path, ...]
    missing_artifacts: tuple[Path, ...]
