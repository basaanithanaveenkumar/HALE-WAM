"""Simulator frames with exact depth and normals, from the ALOHA and G1 scenes of our datasets."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from Halo_VLA.data_gen.geometry.depth_normal_estimator import DepthNormalEstimator
from Halo_VLA.inference.rollout.sim_backend import SIM_BACKENDS

#: the camera each robot's training data uses
CAMERAS = {"aloha": "overhead_cam", "g1": "world_cam"}


@dataclass(frozen=True)
class SimDepthFrame:
    """One rendered frame: ``rgb uint8 [S, S, 3]``, ``depth [S, S]`` metres, ``normal [S, S, 3]``."""

    robot: str
    rgb: np.ndarray
    depth: np.ndarray
    normal: np.ndarray


class SimDepthScenes:
    """Renders random scenes of the generator's tasks after a few random arm movements, with the
    renderer's depth (exact) and normals computed from it with the true focal length.

    Args:
        sim_dir, menagerie_dir: the generator code and the robot models.
        size: square image size.
    """

    def __init__(self, sim_dir: str, menagerie_dir: str, size: int = 224) -> None:
        self.sim_dir, self.menagerie_dir, self.size = sim_dir, menagerie_dir, size

    def frames(self, robot: str, count: int, seed: int = 0) -> list[SimDepthFrame]:
        backend = SIM_BACKENDS.get(robot)(self.sim_dir, self.menagerie_dir)
        model, data = backend._env.m, backend._env.d
        camera = self._camera(model, robot)
        renderer = mujoco.Renderer(model, self.size, self.size)
        focal = self.size / 2 / np.tan(np.radians(model.cam_fovy[model.camera(camera).id]) / 2)
        rng, frames, attempt = np.random.default_rng(seed), [], 0
        try:
            while len(frames) < count:
                task = backend.task_names[attempt % len(backend.task_names)]
                if backend.reset(task, (2000, seed, attempt)) is None:
                    attempt += 1
                    continue
                attempt += 1
                # move the arms somewhere new, so frames differ beyond the object layout
                target = backend.state() + rng.normal(0, 0.15, backend.state().shape)
                for _ in range(int(rng.integers(5, 30))):
                    backend.step(target)
                renderer.update_scene(data, camera=camera)
                rgb = renderer.render().copy()
                renderer.enable_depth_rendering()
                renderer.update_scene(data, camera=camera)
                depth = renderer.render().astype(np.float64)
                renderer.disable_depth_rendering()
                normal = DepthNormalEstimator().estimate(depth[None], np.array([focal]))[0]
                frames.append(SimDepthFrame(robot, rgb, depth, normal))
        finally:
            renderer.close()
        return frames

    @staticmethod
    def _camera(model, robot: str) -> str:
        wanted = CAMERAS[robot]
        names = [model.camera(i).name for i in range(model.ncam)]
        return wanted if wanted in names else names[0]
