"""Rebuild generated episodes and record what the original recording left out."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError
from Navik_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Navik_VLA.data.generation.geometry_cache import GeometryCache
from Navik_VLA.data.generation.sim_replay.frame_recorder import FrameRecorder
from Navik_VLA.data.generation.sim_replay.replay_robot import ReplayRobot
from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree, TorchKinematics

#: recorded and replayed joint states must agree this closely (radians / metres)
MATCH_TOLERANCE = 1e-3


class SimReplayPipeline:
    """For every chosen episode of ``source``: find the generator seed that reproduces it, replay
    it with every camera recording, and write to ``out``:

    - a LeRobot dataset with **all** cameras (``videos/<chunk>/<camera>/episode_*.mp4``), the
      same states, actions and instructions;
    - exact depth and normals per camera in the geometry cache format (``geometry/``), read with
      ``data.droid.geometry_teacher: sim``;
    - ``kinematics/episode_*.npz``: the full ``qpos`` and every camera's world pose per frame;
    - ``meta/cameras.json`` (intrinsics and mounts) and ``meta/replay_report.json``, including the
      gap between commanded and realized motion.

    Args:
        robot: the robot's generator.
        source: the recorded dataset.
        out: the folder to write.
        size: image side.
        seed: the generator's ``--seed`` (0 by default).
    """

    def __init__(
        self,
        robot: ReplayRobot,
        source: str | Path,
        out: str | Path,
        size: int = 224,
        seed: int = 0,
    ) -> None:
        self.robot, self.source, self.out = robot, Path(source), Path(out)
        self.size, self.seed = size, seed
        if not (self.source / "meta" / "episodes.jsonl").is_file():
            raise DatasetNotFoundError(f"not a LeRobot dataset: {self.source}")
        self.rigs = [
            CameraRig.from_mujoco(robot.model, camera, key, size)
            for key, camera in robot.cameras.items()
        ]
        self.tree = KinematicTree.from_mujoco(robot.model, robot.data, robot.joint_names())
        self.kinematics = TorchKinematics(self.tree)
        self.labels = GeometryCache(self.out / "geometry", size, teacher="sim")
        self._normals = DepthNormalEstimator()

    def run(self, episodes: list[int]) -> dict:
        report = {"episodes": {}, "not_found": []}
        for index in episodes:
            recorded = self._recorded_states(index)
            found = self._find_attempt(index, recorded)
            if found is None:
                logger.warning("episode {}: no attempt reproduces the recorded states", index)
                report["not_found"].append(index)
                continue
            report["episodes"][index] = self._replay(index, found)
            logger.info("episode {}: attempt {}, {}", index, found, report["episodes"][index])
        self._finish(report)
        return report

    def _recorded_states(self, index: int) -> np.ndarray:
        path = self.source / "data" / f"chunk-{index // 1000:03d}" / f"episode_{index:06d}.parquet"
        if not path.is_file():
            raise DatasetNotFoundError(f"episode {index} is not in {self.source}")
        return np.asarray(
            pq.read_table(path, columns=["observation.state"]).column(0).to_pylist(), np.float32
        )

    def _find_attempt(self, index: int, recorded: np.ndarray) -> int | None:
        task = self.robot.task_for(index)
        for attempt in range(self.robot.max_attempts):
            episode = self.robot.run(
                task, np.random.default_rng([self.seed, index, attempt]), render=False
            )
            if episode is None:
                continue
            states = episode["states"]
            if len(states) == len(recorded) and np.allclose(states, recorded, atol=MATCH_TOLERANCE):
                return attempt
            return None  # the generator kept the first success; a different one means a mismatch
        return None

    def _replay(self, index: int, attempt: int) -> dict:
        robot = self.robot
        recorder = FrameRecorder(robot.model, robot.data, robot.cameras, self.size)
        robot.env.cams = list(robot.cameras)
        robot.env.frames = recorder  # the generator renders through env.frames() every step
        try:
            task = robot.task_for(index)
            episode = robot.run(
                task, np.random.default_rng([self.seed, index, attempt]), render=True
            )
        finally:
            del robot.env.frames  # back to the generator's own method
            recorder.close()
        writer = robot.writer()
        writer.write_episode(
            self.out,
            index,
            robot.fps,
            robot.family(task),
            episode["instruction"],
            episode["states"],
            episode["actions"],
            episode["extra"],
            episode["videos"],
        )
        # 1. Exact depth and normals per camera, keyed by the video they belong to.
        for rig in self.rigs:
            depth = np.stack(recorder.depth[rig.key]).astype(np.float64)
            focal = np.full(len(depth), rig.intrinsics[0][0])
            valid = (
                np.isfinite(depth)
                & (depth > 0)
                & (depth < 0.99 * float(depth.max()) + (depth.max() == depth.min()))
            )
            video = (
                self.out
                / "videos"
                / f"chunk-{index // 1000:03d}"
                / rig.key
                / f"episode_{index:06d}.mp4"
            )
            self.labels.write(video, depth, self._normals.estimate(depth, focal), valid)
        # 2. Joint positions and camera poses per frame.
        target = self.out / "kinematics" / f"episode_{index:06d}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        qpos = np.stack(recorder.qpos)
        np.savez_compressed(
            target,
            qpos=qpos,
            gravity_offset=self._gravity_offset(qpos),
            **{rig.key: np.stack(recorder.poses[rig.key]) for rig in self.rigs},
        )
        return self._gap(episode, recorder)

    def _gravity_offset(self, qpos: np.ndarray) -> np.ndarray:
        """Per frame, what the generator adds to each joint target so a position servo holds the
        arm against gravity: ``gravity torque / stiffness`` at that pose (``[T, J]``). Subtracting
        it from an action gives the pose the action aims for."""
        import mujoco

        model, scratch = self.robot.model, mujoco.MjData(self.robot.model)
        joints = [model.joint(name) for name in self.robot.joint_names()]
        dofs = [j.dofadr[0] for j in joints]
        stiffness = model.actuator_gainprm[: len(joints), 0]
        offsets = []
        for q in qpos:
            scratch.qpos[:], scratch.qvel[:], scratch.qacc[:] = q, 0.0, 0.0
            mujoco.mj_inverse(model, scratch)
            offsets.append(scratch.qfrc_inverse[dofs] / stiffness)
        offsets = np.stack(offsets)
        offsets[:, [i for i, j in enumerate(joints) if "finger" in j.name]] = (
            0.0  # grippers are not compensated
        )
        return offsets.astype(np.float32)

    def _gap(self, episode: dict, recorder: FrameRecorder) -> dict:
        """How far the realized motion lags the commanded one: the action at ``t`` is the target
        the state at ``t + 1`` should reach."""
        actions, states = episode["actions"][:-1], episode["states"][1:]
        result = {"joint_gap_rad": float(np.abs(actions - states).mean())}
        commanded = torch.tensor(actions, dtype=torch.float64)
        for rig in self.rigs:
            if rig.mount != "moving":
                continue
            predicted = self.kinematics.camera_poses(commanded, rig).numpy()
            actual = np.stack(recorder.poses[rig.key])[1:]
            result[f"{rig.key}_gap_cm"] = float(
                100 * np.linalg.norm(predicted[:, :3, 3] - actual[:, :3, 3], axis=1).mean()
            )
            cosine = (
                np.trace(
                    np.transpose(predicted[:, :3, :3], (0, 2, 1)) @ actual[:, :3, :3],
                    axis1=1,
                    axis2=2,
                )
                - 1
            ) / 2
            result[f"{rig.key}_gap_deg"] = float(
                np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean()
            )
        return result

    def _finish(self, report: dict) -> None:
        robot = self.robot
        robot.writer().assemble(
            self.out,
            robot.fps,
            robot.robot_type,
            robot.state_names(),
            robot.state_names(),
            list(robot.cameras),
            (self.size, self.size),
            {"observation.environment_state": 6},
        )
        meta = self.out / "meta"
        (meta / "cameras.json").write_text(
            json.dumps([rig.to_dict() for rig in self.rigs], indent=1)
        )
        self.tree.save(
            meta / "kinematics.npz"
        )  # what training needs to rebuild the robot without MuJoCo
        (meta / "replay_report.json").write_text(json.dumps(report, indent=1))
