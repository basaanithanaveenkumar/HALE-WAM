"""Uniform binning of continuous actions (Brohan et al., 2023, RT-2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from Navik_VLA.core.exceptions import NavikVLAConfigError

#: a value range narrower than this (a joint that never moves) is widened to it
MINIMUM_SPAN = 1e-6


class ActionTokenizer:
    """Each action value ``d`` is clipped to ``[low[d], high[d]]`` and cut into ``bins`` equal
    bins; token ``k`` decodes to the centre of bin ``k``. Works for any number of values per
    step, so one class serves every robot; the bounds come from that robot's data.

    Args:
        low, high: per-value bounds ``[D]``.
        bins: tokens per value (256 in RT-2).
    """

    def __init__(self, low: np.ndarray, high: np.ndarray, bins: int = 256) -> None:
        low, high = np.asarray(low, np.float64), np.asarray(high, np.float64)
        if low.shape != high.shape or low.ndim != 1:
            raise NavikVLAConfigError(f"low {low.shape} and high {high.shape} must both be [D]")
        if bins < 2:
            raise NavikVLAConfigError(f"bins must be at least 2, got {bins}")
        self.low, self.bins = low, bins
        self.high = np.maximum(high, low + MINIMUM_SPAN)

    @classmethod
    def fit(
        cls,
        actions: np.ndarray,
        bins: int = 256,
        low_quantile: float = 0.01,
        high_quantile: float = 0.99,
    ) -> ActionTokenizer:
        """Bounds from the data: the quantiles keep rare outliers from widening every bin."""
        actions = np.asarray(actions, np.float64)
        if actions.ndim != 2 or len(actions) == 0:
            raise NavikVLAConfigError(f"fit needs actions [N, D] with N > 0, got {actions.shape}")
        if not 0 <= low_quantile < high_quantile <= 1:
            raise NavikVLAConfigError("need 0 <= low_quantile < high_quantile <= 1")
        low, high = np.quantile(actions, [low_quantile, high_quantile], axis=0)
        return cls(low, high, bins)

    @property
    def num_values(self) -> int:
        """``D``, action values per step."""
        return len(self.low)

    @property
    def bin_width(self) -> np.ndarray:
        return (self.high - self.low) / self.bins

    def encode(self, actions: np.ndarray) -> np.ndarray:
        """``[..., D]`` actions -> ``[..., D]`` integer tokens in ``[0, bins)``."""
        actions = np.asarray(actions, np.float64)
        self._check(actions.shape)
        position = (np.clip(actions, self.low, self.high) - self.low) / self.bin_width
        return np.minimum(
            position.astype(np.int64), self.bins - 1
        )  # the top edge joins the last bin

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        """``[..., D]`` tokens -> ``[..., D]`` actions at the bin centres (float32)."""
        tokens = np.asarray(tokens)
        self._check(tokens.shape)
        if tokens.size and (tokens.min() < 0 or tokens.max() >= self.bins):
            raise ValueError(f"tokens must lie in [0, {self.bins})")
        return (self.low + (tokens + 0.5) * self.bin_width).astype(np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "scheme": "uniform",
                    "bins": self.bins,
                    "low": self.low.tolist(),
                    "high": self.high.tolist(),
                },
                indent=1,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> ActionTokenizer:
        path = Path(path)
        if not path.is_file():
            raise NavikVLAConfigError(
                f"action tokenizer not found: {path}; run hale-wam-action-tokens on the dataset"
            )
        saved = json.loads(path.read_text())
        return cls(np.array(saved["low"]), np.array(saved["high"]), int(saved["bins"]))

    def _check(self, shape: tuple[int, ...]) -> None:
        if not shape or shape[-1] != self.num_values:
            raise ValueError(f"expected [..., {self.num_values}] values, got {shape}")
