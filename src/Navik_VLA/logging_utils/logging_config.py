"""Validated configuration for loguru and TensorBoard logging (Section 9.7)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from hale_core.config.sections.common import StrictModel

_DEFAULT_CONFIG_PATH = Path("configs/logging/default.yaml")


class LoggingConfig(StrictModel):
    """Settings controlling loguru sinks, rotation, and TensorBoard intervals."""

    console_level: str = "INFO"
    file_level: str = "DEBUG"
    rotation: str = "50 MB"
    retention: str | int | None = None
    enqueue: bool = True
    diagnose: Literal[False] = False
    log_interval: int = 10
    metric_interval: int = 10
    image_interval: int = 100
    histogram_interval: int = 500


def load_logging_config(path: Path | str | None = None) -> LoggingConfig:
    """Load and validate a logging YAML config, falling back to built-in defaults."""
    target = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
    if not target.exists():
        if path is not None:
            raise FileNotFoundError(f"Logging config not found: {target}")
        return LoggingConfig()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return LoggingConfig.model_validate(raw)
