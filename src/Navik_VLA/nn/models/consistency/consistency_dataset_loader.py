"""Dataset metadata loader for building ``DepthActionConsistency`` from disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from Navik_VLA.data.datasets.droid_dataset.joint_scaler import JointScaler
from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree


class ConsistencyDatasetLoader:
    """Loads camera rigs, kinematic tree, and optional joint scaler from ``sim-replay`` output."""

    @staticmethod
    def load(
        root: str | Path,
        camera_keys: list[str],
    ) -> tuple[KinematicTree, list[CameraRig], JointScaler | None]:
        """Load ``(tree, rigs, scaler)`` matching ``camera_keys`` order from ``root``."""
        base = Path(root)
        cameras_path = base / "meta" / "cameras.json"
        raw_rigs = json.loads(cameras_path.read_text(encoding="utf-8"))
        rigs_by_key: dict[str, Any] = {r["key"]: CameraRig.from_dict(r) for r in raw_rigs}
        missing = [k for k in camera_keys if k not in rigs_by_key]
        if missing:
            raise ValueError(f"{base} has no camera {missing}; it has {sorted(rigs_by_key)}")
        stats_path = base / "meta" / "joint_stats.json"
        scaler = JointScaler.load(stats_path)[0] if stats_path.is_file() else None
        tree = KinematicTree.load(base / "meta" / "kinematics.npz")
        ordered_rigs = [rigs_by_key[k] for k in camera_keys]
        return tree, ordered_rigs, scaler
