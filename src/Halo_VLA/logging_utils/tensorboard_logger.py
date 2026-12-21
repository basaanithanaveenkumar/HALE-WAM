"""Rank-safe TensorBoard writer with stable Section 9.7 tag helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    """Thin TensorBoard wrapper writing only on rank 0 with stable tags."""

    def __init__(
        self,
        log_dir: Path | str,
        *,
        rank: int = 0,
        purge_step: int | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.rank = rank
        self.purge_step = purge_step
        self._writer: SummaryWriter | None = None
        if rank == 0:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=str(self.log_dir), purge_step=purge_step)

    @property
    def enabled(self) -> bool:
        """Whether this rank owns an active TensorBoard writer."""
        return self._writer is not None

    def log_loss(self, name: str, value: float, step: int) -> None:
        """Record a training loss term under ``train/loss/<name>``."""
        if self._writer is not None:
            self._writer.add_scalar(f"train/loss/{name}", float(value), step)

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Record an evaluation metric under ``eval/metric/<name>``."""
        if self._writer is not None:
            self._writer.add_scalar(f"eval/metric/{name}", float(value), step)

    def log_lr(self, value: float, step: int) -> None:
        """Record learning rate under ``optim/learning_rate``."""
        if self._writer is not None:
            self._writer.add_scalar("optim/learning_rate", float(value), step)

    def log_grad_norm(self, value: float, step: int) -> None:
        """Record gradient norm under ``optim/grad_norm``."""
        if self._writer is not None:
            self._writer.add_scalar("optim/grad_norm", float(value), step)

    def log_throughput(self, value: float, step: int) -> None:
        """Record throughput under ``performance/samples_per_second``."""
        if self._writer is not None:
            self._writer.add_scalar("performance/samples_per_second", float(value), step)

    def log_gpu_memory(self, value: float, step: int) -> None:
        """Record GPU memory under ``system/gpu_memory``."""
        if self._writer is not None:
            self._writer.add_scalar("system/gpu_memory", float(value), step)

    def log_text(self, tag: str, text: str, step: int = 0) -> None:
        """Record text such as the resolved recipe YAML."""
        if self._writer is not None:
            self._writer.add_text(tag, text, step)

    def log_hparams(self, hparam_dict: dict[str, Any], metric_dict: dict[str, float]) -> None:
        """Record final hyperparameters alongside summary metrics."""
        if self._writer is not None:
            self._writer.add_hparams(hparam_dict, metric_dict)

    def flush(self) -> None:
        """Flush buffered events to disk."""
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        """Flush and close the writer cleanly."""
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None

    def __enter__(self) -> TensorBoardLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
