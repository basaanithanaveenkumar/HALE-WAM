"""Save, prune and resume training checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn

from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.utils.checkpoint_loader import CheckpointLoader


class CheckpointManager:
    """Checkpoints named ``halo_vla_epoch<N>.pt`` in one folder.

    Args:
        directory: where checkpoints go (created if missing).
        keep_last: newest checkpoints to keep; 0 keeps all.
    """

    PREFIX = "halo_vla_epoch"

    def __init__(self, directory: str | Path, keep_last: int = 3) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last

    def save(self, epoch: int, global_step: int, config: Any, network: nn.Module, optimizer, scheduler, scaler) -> Path:
        """Write the epoch's checkpoint atomically (temporary file, then rename) and prune old ones."""
        path = self.directory / f"{self.PREFIX}{epoch}.pt"
        temporary = self.directory / f".tmp_epoch{epoch}.pt"
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": network.state_dict(),  # unwrapped module: no DDP prefix
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "config": config,
            },
            temporary,
        )
        temporary.replace(path)
        logger.info("Saved checkpoint -> {}", path)
        self._prune()
        return path

    def _prune(self) -> None:
        if self.keep_last <= 0:
            return
        checkpoints = sorted(
            self.directory.glob(f"{self.PREFIX}*.pt"), key=lambda p: int(p.stem.removeprefix(self.PREFIX))
        )
        for old in checkpoints[: -self.keep_last]:
            old.unlink()
            logger.info("Removed old checkpoint {}", old)

    @staticmethod
    def resume(
        path: str | Path, device: torch.device, config: Any, network: nn.Module, optimizer, scheduler, scaler
    ) -> tuple[int, int]:
        """Restore a run from ``path``.

        Returns:
            ``(first epoch to train, global step)``.

        Raises:
            CheckpointNotFoundError: when the file does not exist.
            HaloVLAConfigError: when the checkpoint uses another positional encoding.
        """
        logger.info("Resuming from checkpoint: {}", path)
        checkpoint = CheckpointLoader.load(path, map_location=device)
        # 1. Weights, after checking they belong to the same kind of model.
        saved = checkpoint.get("config")
        if saved is not None and saved.pos_encoding != config.pos_encoding:
            raise HaloVLAConfigError(
                f"{path} was trained with pos_encoding={saved.pos_encoding}, this run uses "
                f"{config.pos_encoding}; add --model_option pos_encoding={saved.pos_encoding}"
            )
        if saved is not None and saved.flow_prediction != config.flow_prediction:
            raise HaloVLAConfigError(
                f"{path} was trained with flow_prediction={saved.flow_prediction}, this run uses "
                f"{config.flow_prediction}; add --model_option flow_prediction={saved.flow_prediction}"
            )
        network.load_state_dict(checkpoint["model_state_dict"])
        # 2. Optimizer, schedule and loss scale.
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except ValueError as exc:
            # Older checkpoints hold state for frozen parameters too: keep the weights only.
            logger.warning("optimizer state not restored ({}); continuing with fresh moments", exc)
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        # 3. Counters.
        epoch, step = checkpoint.get("epoch", 0), checkpoint.get("global_step", 0)
        logger.info("Resumed at epoch {} / global_step {}", epoch, step)
        return epoch + 1, step
