"""Per-joint standardisation of actions and states."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class JointScaler:
    """Shift and scale every joint to mean 0, standard deviation 1.

    Absolute joint targets differ a lot in range (an elbow moves by radians, a gripper by
    centimetres). Without scaling the small joints hardly count in the loss. Joints that never
    move keep a scale of 1, so they map to 0 and come back as their recorded constant.
    """

    mean: np.ndarray  # [D]
    std: np.ndarray  # [D]

    #: below this spread a joint is treated as constant
    MIN_STD = 1e-4

    @classmethod
    def fit(cls, values: np.ndarray) -> JointScaler:
        """Estimate the statistics from ``[N, D]`` recorded values."""
        if values.ndim != 2 or len(values) == 0:
            raise ValueError(f"expected a non-empty [N, D] array, got shape {values.shape}")
        std = values.std(axis=0)
        return cls(
            values.mean(axis=0).astype(np.float32),
            np.where(std < cls.MIN_STD, 1.0, std).astype(np.float32),
        )

    def normalise(self, values: np.ndarray) -> np.ndarray:
        """Recorded units -> model units, for any ``[..., D]`` array."""
        return ((values - self.mean) / self.std).astype(np.float32)

    def denormalise(self, values: np.ndarray) -> np.ndarray:
        """Model units -> recorded units."""
        return (values * self.std + self.mean).astype(np.float32)

    @staticmethod
    def save(path: Path, action: JointScaler, state: JointScaler) -> None:
        """Write both scalers to one JSON file, so inference can undo the training scale."""
        payload = {
            name: {"mean": scaler.mean.tolist(), "std": scaler.std.tolist()}
            for name, scaler in (("action", action), ("state", state))
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1))

    @classmethod
    def load(cls, path: Path) -> tuple[JointScaler, JointScaler]:
        """Read ``(action_scaler, state_scaler)`` written by :meth:`save`."""
        payload = json.loads(Path(path).read_text())
        return tuple(
            cls(
                np.array(payload[name]["mean"], np.float32),
                np.array(payload[name]["std"], np.float32),
            )
            for name in ("action", "state")
        )
