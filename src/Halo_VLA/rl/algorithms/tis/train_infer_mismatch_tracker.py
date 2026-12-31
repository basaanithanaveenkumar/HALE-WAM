"""Running diagnostics tracker for training-inference log-prob mismatch."""

from __future__ import annotations

import torch
from loguru import logger

from Halo_VLA.rl.algorithms.tis.tis_config import TISConfig


class TrainInferMismatchTracker:
    """Tracks running L1/max log-prob divergence and k3 mismatch KL with collapse alerts."""

    def __init__(self, config: TISConfig | None = None) -> None:
        self.config = config if config is not None else TISConfig()
        self.reset()

    def reset(self) -> None:
        """Reset all running divergence accumulators and alert counters."""
        self._l1_sum: float = 0.0
        self._kl_sum: float = 0.0
        self._max_diff: float = 0.0
        self._alert_count: int = 0
        self._num_updates: int = 0
        self._is_alerting: bool = False

    def update(
        self,
        log_prob_infer: torch.Tensor,
        log_prob_train: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Record one batch of rollout-vs-trainer log-probs and emit alert if KL spikes."""
        if log_prob_infer.shape != log_prob_train.shape:
            raise ValueError(
                f"Shape mismatch: log_prob_infer {tuple(log_prob_infer.shape)} vs "
                f"log_prob_train {tuple(log_prob_train.shape)}"
            )
        if not torch.isfinite(log_prob_infer).all() or not torch.isfinite(log_prob_train).all():
            raise ValueError("log_prob_infer and log_prob_train must be finite")

        with torch.no_grad():
            diff = log_prob_train - log_prob_infer  # [B] or [B, T]
            safe_diff = diff.clamp(-self.config.max_log_ratio, self.config.max_log_ratio)
            abs_diff = diff.abs()  # [B] or [B, T]
            k3_kl = (torch.exp(safe_diff) - 1.0) - safe_diff  # [B] or [B, T]

            if mask is not None:
                if mask.shape != diff.shape:
                    raise ValueError(
                        f"mask shape {tuple(mask.shape)} must match diff shape {tuple(diff.shape)}"
                    )
                valid = mask.to(device=diff.device, dtype=torch.float32)
                denom = valid.sum().clamp_min(1.0)
                l1_val = float((abs_diff * valid).sum().item() / denom.item())
                kl_val = float((k3_kl * valid).sum().item() / denom.item())
                masked_abs = torch.where(valid > 0.0, abs_diff, torch.zeros_like(abs_diff))
                max_val = float(masked_abs.max().item())
            else:
                l1_val = float(abs_diff.mean().item())
                kl_val = float(k3_kl.mean().item())
                max_val = float(abs_diff.max().item())

        self._l1_sum += l1_val
        self._kl_sum += kl_val
        self._max_diff = max(self._max_diff, max_val)
        self._num_updates += 1
        alert = kl_val > self.config.kl_alert_threshold
        self._is_alerting = alert
        if alert:
            self._alert_count += 1
            logger.warning(
                "Train-inference mismatch alert: k3_kl={:.5f} exceeds threshold={:.5f} "
                "(l1={:.5f}, max={:.5f})",
                kl_val,
                self.config.kl_alert_threshold,
                l1_val,
                max_val,
            )
        return {
            "log_prob_l1": l1_val,
            "log_prob_max": max_val,
            "mismatch_kl": kl_val,
            "alert": float(alert),
        }

    def summary(self) -> dict[str, float]:
        """Return running mean/max divergence statistics and total collapse alerts."""
        if self._num_updates == 0:
            return {
                "mean_log_prob_l1": 0.0,
                "max_log_prob_diff": 0.0,
                "mean_mismatch_kl": 0.0,
                "alert_count": 0.0,
                "num_updates": 0.0,
                "is_alerting": 0.0,
            }
        n = float(self._num_updates)
        return {
            "mean_log_prob_l1": self._l1_sum / n,
            "max_log_prob_diff": self._max_diff,
            "mean_mismatch_kl": self._kl_sum / n,
            "alert_count": float(self._alert_count),
            "num_updates": n,
            "is_alerting": float(self._is_alerting),
        }
