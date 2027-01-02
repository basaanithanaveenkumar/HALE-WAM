"""Episode container for MuJoCo simulation behavior cloning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Navik_VLA.data.datasets.sim_camera_track import SimCameraTrack


@dataclass
class SimEpisode:
    """Rendered frames, geometry, camera poses, kinematics, and expert controls of one episode."""

    tracks: list[SimCameraTrack]
    states: np.ndarray
    actions: np.ndarray
    qpos_14: np.ndarray
    ctrl_14: np.ndarray
    phase_texts: list[str]
    policy_dt: float = 0.1
    action_scale: np.ndarray | None = None
