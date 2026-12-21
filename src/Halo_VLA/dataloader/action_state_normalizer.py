"""Per-dataset quantile [-1, 1] and z-score normalization for actions and robot states."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


class ActionStateNormalizer:
    """Normalizes actions and states using offline dataset statistics (π0 / GR00T style).

    Supports:
    - ``quantile``: maps the 1st–99th percentile range linearly into ``[-1, 1]``.
    - ``zscore``: subtracts mean and divides by std.

    Constant dimensions (zero span/std) are mapped cleanly without division by zero.
    """

    def __init__(self, mode: str = "quantile", eps: float = 1e-6) -> None:
        if mode not in ("quantile", "zscore"):
            raise ValueError(f"mode must be 'quantile' or 'zscore', got {mode!r}")
        self.mode = mode
        self.eps = float(eps)
        self.action_center: np.ndarray | None = None
        self.action_scale: np.ndarray | None = None
        self.state_center: np.ndarray | None = None
        self.state_scale: np.ndarray | None = None

    def _compute_stats(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = np.asarray(arr, dtype=np.float32).reshape(-1, arr.shape[-1])
        if self.mode == "quantile":
            q01 = np.percentile(flat, 1.0, axis=0).astype(np.float32)
            q99 = np.percentile(flat, 99.0, axis=0).astype(np.float32)
            center = 0.5 * (q01 + q99)
            scale = 0.5 * (q99 - q01)
            scale = np.where(scale < self.eps, 1.0, scale).astype(np.float32)
            return center, scale
        center = np.mean(flat, axis=0).astype(np.float32)
        scale = np.std(flat, axis=0).astype(np.float32)
        scale = np.where(scale < self.eps, 1.0, scale).astype(np.float32)
        return center, scale

    def fit(self, actions: np.ndarray, states: np.ndarray | None = None) -> "ActionStateNormalizer":
        """Compute normalization statistics from offline ``actions`` and optional ``states``."""
        self.action_center, self.action_scale = self._compute_stats(actions)
        if states is not None:
            self.state_center, self.state_scale = self._compute_stats(states)
        return self

    @staticmethod
    def _apply(x: np.ndarray | torch.Tensor, center: np.ndarray, scale: np.ndarray, inverse: bool = False):
        if isinstance(x, torch.Tensor):
            c = torch.as_tensor(center, device=x.device, dtype=x.dtype)
            s = torch.as_tensor(scale, device=x.device, dtype=x.dtype)
            return (x * s + c) if inverse else ((x - c) / s)
        arr = np.asarray(x, dtype=np.float32)
        return (arr * scale + center) if inverse else ((arr - center) / scale)

    def normalize_action(self, x: np.ndarray | torch.Tensor):
        if self.action_center is None or self.action_scale is None:
            return x
        return self._apply(x, self.action_center, self.action_scale, inverse=False)

    def unnormalize_action(self, x: np.ndarray | torch.Tensor):
        if self.action_center is None or self.action_scale is None:
            return x
        return self._apply(x, self.action_center, self.action_scale, inverse=True)

    def normalize_state(self, x: np.ndarray | torch.Tensor):
        if self.state_center is None or self.state_scale is None:
            return x
        return self._apply(x, self.state_center, self.state_scale, inverse=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "eps": self.eps,
            "action_center": self.action_center.tolist() if self.action_center is not None else None,
            "action_scale": self.action_scale.tolist() if self.action_scale is not None else None,
            "state_center": self.state_center.tolist() if self.state_center is not None else None,
            "state_scale": self.state_scale.tolist() if self.state_scale is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionStateNormalizer":
        norm = cls(mode=str(data.get("mode", "quantile")), eps=float(data.get("eps", 1e-6)))
        for field_name in ("action_center", "action_scale", "state_center", "state_scale"):
            raw = data.get(field_name)
            if raw is not None:
                setattr(norm, field_name, np.asarray(raw, dtype=np.float32))
        return norm

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ActionStateNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
