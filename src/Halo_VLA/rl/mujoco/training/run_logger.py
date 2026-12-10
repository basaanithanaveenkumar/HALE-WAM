"""Metrics to the console, a JSON-lines file and TensorBoard."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger


class RunLogger:
    """Args:
    output_dir: receives ``metrics.jsonl`` and, with ``tensorboard``, ``tb/``.
    tensorboard: also write TensorBoard events.
    """

    def __init__(self, output_dir: str | Path, tensorboard: bool = True) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = (self.output_dir / "metrics.jsonl").open("a")
        self._writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(str(self.output_dir / "tb"))

    def log(self, kind: str, steps: int, metrics: dict[str, float]) -> None:
        """One record of ``kind`` (``train`` or ``eval``) at ``steps`` environment steps."""
        self._file.write(json.dumps({"kind": kind, "steps": steps, **metrics}) + "\n")
        self._file.flush()
        if self._writer is not None:
            for name, value in metrics.items():
                self._writer.add_scalar(f"{kind}/{name}", value, steps)
        shown = "  ".join(f"{k}={v:.4g}" for k, v in metrics.items())
        logger.info("{} {:>9,} steps  {}", kind, steps, shown)

    def close(self) -> None:
        self._file.close()
        if self._writer is not None:
            self._writer.close()
