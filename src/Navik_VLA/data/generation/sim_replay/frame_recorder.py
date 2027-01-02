"""Stands in for the generator's ``env.frames()``: every camera's picture, depth and pose."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.nn.blocks.kinematics.camera_rig import MUJOCO_TO_OPENCV


class FrameRecorder:
    """The generator calls ``env.frames()`` once per step, before acting; replacing it with this
    object records, for every camera, the RGB picture the generator would have rendered (same
    renderer flags), the exact depth in metres and the camera pose, plus the full ``qpos``.

    Args:
        model, data: the generator's MuJoCo objects.
        cameras: dataset camera key -> simulator camera name.
        size: image side (the generator's 224).
    """

    def __init__(self, model, data, cameras: dict[str, str], size: int) -> None:
        self.model, self.data, self.cameras = model, data, cameras
        self.renderer = mujoco.Renderer(model, size, size)
        self.depth: dict[str, list[np.ndarray]] = {k: [] for k in cameras}
        self.poses: dict[str, list[np.ndarray]] = {k: [] for k in cameras}
        self.qpos: list[np.ndarray] = []

    def __call__(self) -> dict[str, np.ndarray]:
        pictures = {}
        for key, camera in self.cameras.items():
            self.renderer.update_scene(self.data, camera=camera)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False  # as the generator
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            pictures[key] = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera=camera)
            self.depth[key].append(self.renderer.render().astype(np.float32))
            self.renderer.disable_depth_rendering()
            cid = self.model.camera(camera).id
            pose = np.eye(4)
            pose[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ MUJOCO_TO_OPENCV
            pose[:3, 3] = self.data.cam_xpos[cid]
            self.poses[key].append(pose)
        self.qpos.append(self.data.qpos.copy())
        return pictures

    def close(self) -> None:
        self.renderer.close()
