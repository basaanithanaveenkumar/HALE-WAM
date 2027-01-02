"""Everything needed to evaluate or continue a run, in one file."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger

from Navik_VLA.core.exceptions import CheckpointNotFoundError


class RLCheckpoint:
    """``config`` (the run config as a dict), ``steps``, ``policy``, ``value`` (or ``None``),
    ``normalizer`` and ``algorithm`` (optimizer states)."""

    @staticmethod
    def save(path: str | Path, **parts) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(parts, path)
        logger.info("saved checkpoint {} ({} steps)", path, parts.get("steps"))

    @staticmethod
    def load(path: str | Path, device: str = "cpu") -> dict:
        path = Path(path)
        if not path.exists():
            raise CheckpointNotFoundError(f"checkpoint not found: {path}")
        # our own file with numpy statistics in it: not loadable with weights_only
        return torch.load(path, map_location=device, weights_only=False)
