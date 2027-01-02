"""Immutable runtime configuration shared across training epochs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from Navik_VLA.training.ddp_session import DDPSession


@dataclass
class EpochRunnerConfig:
    """Immutable runtime dependencies shared across training epochs."""

    session: DDPSession
    device: torch.device
    amp_dtype: torch.dtype | None
    use_amp: bool
    accumulate_steps: int
    grad_clip: float
    checkpoint_dir: Path
    dataset_label: str
    args: argparse.Namespace
    calibration_cache: Any = None
    gpu_monitor: Any = None
    temporal_curriculum: Any = None
    total_epochs: int = 1
    eval_every_steps: int = 0
    val_callback: Any = None
