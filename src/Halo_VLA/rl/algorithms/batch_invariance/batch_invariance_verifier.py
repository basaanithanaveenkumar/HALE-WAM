"""Verifier for batch-invariant inference across dynamic batch sizes."""

from __future__ import annotations

from typing import Any

import torch
from loguru import logger
from torch import nn

from Halo_VLA.rl.algorithms.batch_invariance.batch_invariance_config import (
    BatchInvarianceConfig,
)
from Halo_VLA.rl.registry import ALGORITHMS


class BatchInvarianceVerifier:
    """Measure output drift and greedy argmax flips across dynamic batch sizes.

    Runs a single reference query ``x_ref`` alone (``B=1``) and compares its
    output against the same query packed inside larger batches with random
    companion rows. Registered under ``"batch_invariance"`` in ``ALGORITHMS``.
    """

    def __init__(self, config: BatchInvarianceConfig | None = None) -> None:
        self.config = config if config is not None else BatchInvarianceConfig()

    def _build_batch(
        self,
        x_ref: torch.Tensor,
        batch_size: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Pack ``x_ref`` at index 0 alongside ``batch_size - 1`` random companions."""
        if batch_size == 1:
            return x_ref  # [1, ...]
        comp_shape = (batch_size - 1, *x_ref.shape[1:])
        companions = torch.randn(
            comp_shape,
            dtype=x_ref.dtype,
            device=x_ref.device,
            generator=generator,
        )  # [B-1, ...]
        return torch.cat([x_ref, companions], dim=0)  # [B, ...]

    def _compare_outputs(
        self,
        y_ref: torch.Tensor,
        y_row: torch.Tensor,
    ) -> tuple[float, float, float]:
        """Compute ``(max_abs_diff, mean_abs_diff, argmax_flip)`` for one batch size."""
        diff = (y_row - y_ref).abs()  # [...]
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        ref_argmax = y_ref.argmax(dim=-1)  # [...]
        row_argmax = y_row.argmax(dim=-1)  # [...]
        flip_rate = float((ref_argmax != row_argmax).float().mean().item())
        return max_abs, mean_abs, flip_rate

    def verify(
        self,
        module: nn.Module,
        x_ref: torch.Tensor,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Verify batch invariance of ``module`` on reference query ``x_ref``.

        Args:
            module: Neural module mapping ``[B, ...]`` to ``[B, ...]``.
            x_ref: Single reference input tensor with leading dimension ``1``.
            seed: Random seed used to synthesize companion rows.

        Returns:
            Dictionary containing aggregate ``max_abs_diff``, ``mean_abs_diff``,
            ``is_bitwise_invariant``, ``argmax_flip_rate``, and ``per_batch_size``.
        """
        if x_ref.ndim < 2 or x_ref.shape[0] != 1:
            raise ValueError(
                f"BatchInvarianceVerifier.verify requires x_ref shape [1, ...], "
                f"got {tuple(x_ref.shape)}"
            )
        was_training = module.training
        module.eval()
        generator = torch.Generator(device=x_ref.device).manual_seed(seed)
        per_batch: dict[int, dict[str, float | bool]] = {}
        try:
            with torch.no_grad():
                y_ref = module(x_ref)[0]  # [...]
                for batch_size in self.config.test_batch_sizes:
                    x_batch = self._build_batch(x_ref, batch_size, generator)  # [B, ...]
                    y_row = module(x_batch)[0]  # [...]
                    max_abs, mean_abs, flip_rate = self._compare_outputs(y_ref, y_row)
                    per_batch[batch_size] = {
                        "max_abs_diff": max_abs,
                        "mean_abs_diff": mean_abs,
                        "argmax_flip_rate": flip_rate,
                        "is_bitwise_invariant": max_abs <= self.config.atol,
                    }
        finally:
            if was_training:
                module.train()

        max_diff = max(float(v["max_abs_diff"]) for v in per_batch.values())
        mean_diff = sum(float(v["mean_abs_diff"]) for v in per_batch.values()) / len(per_batch)
        avg_flip = sum(float(v["argmax_flip_rate"]) for v in per_batch.values()) / len(per_batch)
        is_inv = max_diff <= self.config.atol
        logger.debug(
            "BatchInvarianceVerifier: max_abs_diff={:.3e}, mean_abs_diff={:.3e}, "
            "argmax_flip_rate={:.4f}, invariant={}",
            max_diff,
            mean_diff,
            avg_flip,
            is_inv,
        )
        return {
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "is_bitwise_invariant": is_inv,
            "argmax_flip_rate": avg_flip,
            "per_batch_size": per_batch,
        }


if "batch_invariance" not in ALGORITHMS:
    ALGORITHMS.add("batch_invariance", BatchInvarianceVerifier)
