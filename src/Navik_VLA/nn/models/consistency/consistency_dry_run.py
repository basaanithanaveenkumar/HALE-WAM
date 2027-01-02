"""Check the consistency term on recorded data before training with it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from Navik_VLA.data.generation.geometry_cache import GeometryCache
from Navik_VLA.data.generation.geometry_encoding import decode_depth
from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree, TorchKinematics
from Navik_VLA.nn.models.consistency.moving_camera_consistency import MovingCameraConsistency
from Navik_VLA.nn.models.consistency.static_camera_consistency import StaticCameraConsistency


class ConsistencyDryRun:
    """Feeds the term the **true** future depth with two kinds of motion, per camera:

    - ``realized``: the joint positions the robot actually reached. The disagreement must be
      near zero; if not, a convention is wrong (frames, units, timing, camera calibration).
    - ``commanded``: the recorded actions, which is what the action head learns to predict. Its
      disagreement is the commanded-versus-realized gap, the floor the tolerance must cover.

    Args:
        root: a dataset written by ``hale-wam-sim-replay``.
        frame_stride: steps between the frames compared.
        frames: how many future frames per moment.
    """

    def __init__(
        self, root: str | Path, frame_stride: int = 5, frames: int = 3, size: int = 224
    ) -> None:
        self.root, self.frame_stride, self.frames = Path(root), frame_stride, frames
        meta = self.root / "meta"
        self.rigs = [
            CameraRig.from_dict(r) for r in json.loads((meta / "cameras.json").read_text())
        ]
        self.kinematics = TorchKinematics(KinematicTree.load(meta / "kinematics.npz"))
        self.labels = GeometryCache(self.root / "geometry", size, teacher="sim")
        self.moving = MovingCameraConsistency(tolerance=0.0)
        self.static = StaticCameraConsistency(tolerance=0.0)

    def run(self, episodes: list[int], every: int = 10) -> dict:
        """Mean absolute residual (cm) per camera and kind of motion, over every ``every``-th moment.

        ``commanded_minus_gravity`` subtracts the generator's gravity compensation (stored by the
        replay) from the action: what the action aims for."""
        results: dict = {}
        for rig in self.rigs:
            sums = {"realized": [], "commanded": [], "commanded_minus_gravity": []}
            for episode in episodes:
                if not (self.root / "kinematics" / f"episode_{episode:06d}.npz").is_file():
                    continue  # the replay could not reproduce this episode
                states, actions = self._episode(episode)
                offset = torch.tensor(
                    np.load(self.root / "kinematics" / f"episode_{episode:06d}.npz")[
                        "gravity_offset"
                    ]
                )
                depth = self._depth(episode, rig)
                last = len(states) - 1 - self.frames * self.frame_stride
                for t in range(0, max(last, 0), every):
                    for f in range(self.frames):
                        ahead = (f + 1) * self.frame_stride
                        a = actions[t + ahead - 1]
                        kinds = (
                            ("realized", states[t + ahead]),
                            ("commanded", a),
                            ("commanded_minus_gravity", a - offset[t + ahead]),
                        )
                        for kind, q in kinds:
                            sums[kind].append(
                                self._residual(
                                    rig, depth[t], depth[t + ahead], states[t], q, states[t + ahead]
                                )
                            )
            results[rig.key] = {
                "mount": rig.mount,
                **{k: float(np.mean(v)) for k, v in sums.items() if v},
            }
        return results

    def _episode(self, episode: int) -> tuple[torch.Tensor, torch.Tensor]:
        table = pq.read_table(
            self.root / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet"
        )

        def read(name: str) -> torch.Tensor:
            return torch.tensor(np.asarray(table.column(name).to_pylist()), dtype=torch.float32)

        return read("observation.state"), read("action")

    def _depth(self, episode: int, rig: CameraRig) -> torch.Tensor:
        video = (
            self.root
            / "videos"
            / f"chunk-{episode // 1000:03d}"
            / rig.key
            / f"episode_{episode:06d}.mp4"
        )
        length = len(np.load(self.labels._paths(video)[2], mmap_mode="r"))
        geometry, valid = self.labels.get(video, list(range(length)))
        return torch.where(
            valid > 0.5, decode_depth(geometry[:, :1]), torch.zeros_like(valid)
        )  # [T, 1, H, W]

    def _residual(self, rig, depth_now, depth_future, q_now, q_future, q_true) -> float:
        k = torch.tensor(rig.intrinsics, dtype=torch.float32)[None]
        if rig.mount == "moving":
            now = self.kinematics.camera_poses(q_now[None], rig)
            future = self.kinematics.camera_poses(q_future[None], rig)
            _, info = self.moving(
                depth_now[None], depth_future[None], k, torch.linalg.inv(now) @ future
            )
        else:
            pose = self.kinematics.camera_poses(q_future[None], rig)
            _, info = self.static(
                depth_future[None],
                self.kinematics.surface_points(q_future[None]),
                self.kinematics.surface_points(q_true[None]),
                depth_future[None],
                pose,
                k,
            )
        return float(info["mean_abs_residual_cm"][0])
