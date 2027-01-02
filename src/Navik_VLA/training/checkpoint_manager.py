"""Save, prune and resume training checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError, ModelStateError
from Navik_VLA.training.checkpoint_loader import CheckpointLoader
from Navik_VLA.training.lora_checkpoint import LoRACheckpoint


class CheckpointManager:
    """Save epoch and best checkpoints in one folder.

    When ``metric`` is supplied and ``keep_last == 1``, retains only the single best
    checkpoint (``navik_vla_best.pt``). When ``keep_last > 1``, maintains both
    ``navik_vla_best.pt`` and the latest ``keep_last`` ``navik_vla_epoch<N>.pt`` files.

    Args:
        directory: where checkpoints go (created if missing).
        keep_last: 1 keeps only best when ``metric`` is tracked; >1 keeps last N; 0 keeps all.
    """

    PREFIX = "navik_vla_epoch"
    BEST_NAME = "navik_vla_best.pt"
    BEST_EMA_NAME = "navik_vla_best_ema.pt"

    def __init__(self, directory: str | Path, keep_last: int = 1) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.best_metric: float = float("inf")
        best_path = self.directory / self.BEST_NAME
        if best_path.is_file():
            try:
                ckpt = CheckpointLoader.load(best_path, map_location="cpu")
                if isinstance(ckpt, dict) and ckpt.get("best_metric") is not None:
                    self.best_metric = float(ckpt["best_metric"])
            except Exception:
                pass

    def _write_atomic(self, target: Path, payload: dict[str, Any]) -> Path:
        temporary = self.directory / f".tmp_{target.name}"
        torch.save(payload, temporary)
        temporary.replace(target)
        return target

    def save(
        self,
        epoch: int,
        global_step: int,
        config: Any,
        network: nn.Module,
        optimizer,
        scheduler,
        scaler,
        *,
        metric: float | None = None,
        write_epoch_ckpt: bool = True,
        ema: Any | None = None,
    ) -> Path:
        """Write best and/or epoch checkpoint atomically and prune stale epoch files."""
        base_state = LoRACheckpoint.extract_base_state_dict(network)  # strip LoRA keys and normalize prefixes
        if not base_state:  # refuse empty checkpoints that would silently break downstream warm-start
            logger.error(
                "Refusing to save checkpoint to {}: extracted model_state_dict is empty",
                self.directory,
            )
            raise ModelStateError(
                f"Refusing to save checkpoint to {self.directory}: extracted model_state_dict is empty"
            )
        payload = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": base_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": config,
        }
        if metric is not None:
            payload["metric"] = float(metric)

        best_path = self.directory / self.BEST_NAME
        saved_any = False
        if metric is not None and float(metric) < self.best_metric:
            ema_state: dict[str, torch.Tensor] | None = None
            if ema is not None:
                best_ema_path = self.directory / self.BEST_EMA_NAME
                ema_state = LoRACheckpoint.filter_base_state_dict(
                    ema.ema_state_dict(network)
                )  # extract EMA base weights before writing anything
                if not ema_state:  # guard against empty EMA state dicts atomically
                    logger.error(
                        "Refusing to save EMA checkpoint to {}: extracted model_state_dict is empty",
                        best_ema_path,
                    )
                    raise ModelStateError(
                        f"Refusing to save EMA checkpoint to {best_ema_path}: extracted model_state_dict is empty"
                    )
            self.best_metric = float(metric)
            payload["best_metric"] = self.best_metric
            self._write_atomic(best_path, payload)
            saved_any = True
            logger.info(
                "Saved new best checkpoint -> {} (loss={:.4f}, epoch={})",
                best_path,
                self.best_metric,
                epoch,
            )
            if ema is not None and ema_state is not None:
                ema_payload = dict(payload)
                ema_payload["model_state_dict"] = ema_state
                ema_payload["ema_state_dict"] = ema.state_dict()
                self._write_atomic(best_ema_path, ema_payload)
                logger.info(
                    "Saved new best EMA checkpoint -> {} (loss={:.4f}, epoch={})",
                    best_ema_path,
                    self.best_metric,
                    epoch,
                )

        if self.keep_last == 1 and metric is not None:
            if saved_any:
                LoRACheckpoint.save_adapter(network, self.directory)
            for old in self.directory.glob(f"{self.PREFIX}*.pt"):
                old.unlink()
                logger.info("Removed superseded epoch checkpoint {}", old)
            return best_path

        if not write_epoch_ckpt:
            if saved_any:
                LoRACheckpoint.save_adapter(network, self.directory)
            return best_path if best_path.is_file() else self.directory / f"{self.PREFIX}{epoch}.pt"

        path = self._write_atomic(self.directory / f"{self.PREFIX}{epoch}.pt", payload)
        LoRACheckpoint.save_adapter(network, self.directory)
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
            NavikVLAConfigError: when the checkpoint uses another positional encoding.
        """
        logger.info("Resuming from checkpoint: {}", path)
        checkpoint = CheckpointLoader.load(path, map_location=device)
        # 1. Weights, after checking they belong to the same kind of model.
        saved = checkpoint.get("config")
        if saved is not None and saved.pos_encoding != config.pos_encoding:
            raise NavikVLAConfigError(
                f"{path} was trained with pos_encoding={saved.pos_encoding}, this run uses "
                f"{config.pos_encoding}; add --model_option pos_encoding={saved.pos_encoding}"
            )
        if saved is not None and saved.flow_prediction != config.flow_prediction:
            raise NavikVLAConfigError(
                f"{path} was trained with flow_prediction={saved.flow_prediction}, this run uses "
                f"{config.flow_prediction}; add --model_option flow_prediction={saved.flow_prediction}"
            )
        raw_state = checkpoint["model_state_dict"]
        model_state = network.state_dict()
        norm_to_model: dict[str, str] = {}
        for mkey in model_state:
            norm_to_model.setdefault(LoRACheckpoint.normalize_key(mkey), mkey)
        filtered: dict[str, torch.Tensor] = {}
        has_embedded_lora = False
        for key, tensor in raw_state.items():
            if LoRACheckpoint.is_lora_key(key):
                has_embedded_lora = True
                if key in model_state and model_state[key].shape == tensor.shape:
                    filtered[key] = tensor
                continue
            dst_key = key if key in model_state else norm_to_model.get(LoRACheckpoint.normalize_key(key))
            if dst_key is not None and model_state[dst_key].shape == tensor.shape:
                filtered[dst_key] = tensor
        network.load_state_dict(filtered, strict=False)
        if not LoRACheckpoint.load_adapter_inplace(network, path) and not has_embedded_lora:
            if LoRACheckpoint.find_peft_module(network) is not None:
                logger.warning("No separate lora/ adapter folder found beside {} on resume", path)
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
