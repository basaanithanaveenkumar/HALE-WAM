"""Expert MuJoCo rollout collector for simulation behavior cloning datasets."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import torch
from PIL import Image

from Navik_VLA.data.camera import SimulatorCalibration
from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Navik_VLA.data.datasets.sim_camera_track import SimCameraTrack
from Navik_VLA.data.datasets.sim_episode import SimEpisode
from Navik_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Navik_VLA.data.generation.geometry_encoding import MAX_DEPTH_M, MIN_DEPTH_M
from Navik_VLA.nn.blocks.kinematics import CameraRig
from Navik_VLA.nn.blocks.kinematics.camera_rig import MUJOCO_TO_OPENCV
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv
from Navik_VLA.simulation.robots.bimanual_panda_expert import BimanualPandaExpert
from Navik_VLA.simulation.tasks.hurdle_transfer_expert import HurdleTransferExpert
from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite
from Navik_VLA.simulation.tasks.sim_task_spec import SimTaskSpec


class SimBCEpisodeCollector:
    """Rolls out scripted MuJoCo experts and builds geometry-annotated ``SimEpisode`` objects."""

    PHASE_DESCRIPTIONS: tuple[str, ...] = (
        "Move both ALOHA arms symmetrically into ready position beside the orange bar.",
        "Approach both ends of the orange bar with open grippers.",
        "Close both grippers firmly around the ends of the orange bar.",
        "Lift the orange bar vertically above the dark start stand.",
        "Carry the lifted orange bar horizontally toward the goal stand.",
        "Lower the orange bar directly onto the top of the goal stand.",
        "Open both grippers to release the orange bar onto the goal stand.",
        "Retract both arms clear of the orange bar on the goal stand.",
    )

    def __init__(
        self,
        cfg: HFStreamingConfig,
        cameras: tuple[str, ...],
        task_kind: str,
        img_transform: Any,
        normals: DepthNormalEstimator | None = None,
    ) -> None:
        self.cfg = cfg
        self.cameras = cameras
        self.task_kind = task_kind
        self.img_transform = img_transform
        self.normals = normals if normals is not None else DepthNormalEstimator()

    @classmethod
    def phase_description(cls, elapsed_s: float, waypoint_times: list[float]) -> str:
        """Return the natural-language phase caption for the current waypoint interval."""
        for idx in range(len(waypoint_times) - 1):
            if elapsed_s <= waypoint_times[idx + 1]:
                return cls.PHASE_DESCRIPTIONS[min(idx, len(cls.PHASE_DESCRIPTIONS) - 1)]
        return cls.PHASE_DESCRIPTIONS[-1]

    def _build_env_and_expert(
        self, seed: int, task_spec: SimTaskSpec | None
    ) -> tuple[BimanualEnv, ScriptedExpert | HurdleTransferExpert]:
        if task_spec is not None:
            env = BimanualEnv(task_spec.scene, EnvConfig())
            env.reset(np.random.default_rng(seed))
            expert = ScriptedExpert(env, env.start_offset, lift_height=task_spec.lift_height)
            return env, expert
        scene = (
            SceneConfig(hurdle_height=0.16)
            if self.task_kind == "hurdle_transfer"
            else SceneConfig()
        )
        env = BimanualEnv(scene, EnvConfig())
        env.reset(np.random.default_rng(seed))
        expert = (
            HurdleTransferExpert(env, env.start_offset)
            if self.task_kind == "hurdle_transfer"
            else ScriptedExpert(env, env.start_offset)
        )
        return env, expert

    def _is_panda_task(self) -> bool:
        return self.task_kind in RoboEvalTaskSuite.SPECS

    def _rollout_panda_episode(self, seed: int) -> SimEpisode:
        """Execute one 16-DoF RoboEval ``BimanualPanda`` expert episode."""
        import cv2

        env = BimanualPandaEnv(
            task_family=self.task_kind,
            max_steps=160,
            policy_dt=0.05,
            success_height=RoboEvalTaskSuite.get_spec(self.task_kind).success_height,
        )
        env.reset(np.random.default_rng(seed))  # deterministic object jitter
        expert = BimanualPandaExpert(env)  # smooth DLS-IK waypoints
        renderer = mujoco.Renderer(env.model, self.cfg.img_size, self.cfg.img_size)
        cids = [env.model.camera(name).id for name in self.cameras]
        rigs = [CameraRig.from_mujoco(env.model, name, name, self.cfg.img_size) for name in self.cameras]
        qadr = env._arm_qadr  # 16 actuator-mapped qpos indices

        per_cam_frames: list[list[torch.Tensor]] = [[] for _ in self.cameras]
        per_cam_grays: list[list[np.ndarray]] = [[] for _ in self.cameras]
        per_cam_depth: list[list[np.ndarray]] = [[] for _ in self.cameras]
        per_cam_poses: list[list[np.ndarray]] = [[] for _ in self.cameras]
        states_list: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        qpos_16_list: list[np.ndarray] = []
        ctrl_16_list: list[np.ndarray] = []
        phase_texts: list[str] = []
        try:
            for t in range(env.max_steps):
                for cam_idx, (cam_name, cid) in enumerate(zip(self.cameras, cids)):
                    renderer.update_scene(env.data, camera=cam_name)
                    rgb = renderer.render().copy()
                    per_cam_frames[cam_idx].append(self.img_transform(Image.fromarray(rgb)))
                    per_cam_grays[cam_idx].append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))

                    renderer.enable_depth_rendering()
                    renderer.update_scene(env.data, camera=cam_name)
                    depth_m = renderer.render().astype(np.float32).copy()
                    renderer.disable_depth_rendering()
                    per_cam_depth[cam_idx].append(depth_m)

                    pose = np.eye(4, dtype=np.float64)
                    pose[:3, :3] = env.data.cam_xmat[cid].reshape(3, 3) @ MUJOCO_TO_OPENCV
                    pose[:3, 3] = env.data.cam_xpos[cid]
                    per_cam_poses[cam_idx].append(pose)

                q_now = env.data.qpos[qadr].astype(np.float32).copy()  # [16]
                c_now = env.data.ctrl[: env.ACT_DIM].astype(np.float32).copy()  # [16]
                qpos_16_list.append(q_now)
                ctrl_16_list.append(c_now)
                states_list.append(
                    EmbodimentSlots.pack(q_now, "bimanual_panda", self.cfg.state_dim)
                )

                elapsed = (t + 1) * env.policy_dt
                phase_texts.append(expert.phase_description(elapsed))
                target = expert.control_at(elapsed)
                action = np.clip(
                    (target - env.data.ctrl[: env.ACT_DIM]) / env.action_scale, -1.0, 1.0
                ).astype(np.float32)  # [16] normalized delta action
                actions_list.append(
                    EmbodimentSlots.pack(action, "bimanual_panda", self.cfg.action_dim)
                )
                env.step(action)
        finally:
            renderer.close()

        tracks = self._build_tracks(rigs, per_cam_frames, per_cam_grays, per_cam_depth, per_cam_poses)
        return SimEpisode(
            tracks=tracks,
            states=np.stack(states_list),
            actions=np.stack(actions_list),
            qpos_14=np.stack(qpos_16_list),
            ctrl_14=np.stack(ctrl_16_list),
            phase_texts=phase_texts,
            policy_dt=float(env.policy_dt),
            action_scale=env.action_scale.astype(np.float32).copy(),
        )

    def rollout_episode(
        self, seed: int, task_spec: SimTaskSpec | None = None
    ) -> SimEpisode:
        """Execute one expert episode and render RGB, depth, normals, poses, and controls."""
        if self._is_panda_task():
            return self._rollout_panda_episode(seed)
        import cv2

        env, expert = self._build_env_and_expert(seed, task_spec)
        renderer = mujoco.Renderer(env.model, self.cfg.img_size, self.cfg.img_size)
        cids = [env.model.camera(name).id for name in self.cameras]
        rigs = [
            CameraRig.from_mujoco(env.model, name, name, self.cfg.img_size)
            for name in self.cameras
        ]
        act_qadr = [
            int(env.model.joint(int(env.model.actuator_trnid[i, 0])).qposadr[0])
            for i in range(env.model.nu)
        ]

        per_cam_frames: list[list[torch.Tensor]] = [[] for _ in self.cameras]
        per_cam_grays: list[list[np.ndarray]] = [[] for _ in self.cameras]
        per_cam_depth: list[list[np.ndarray]] = [[] for _ in self.cameras]
        per_cam_poses: list[list[np.ndarray]] = [[] for _ in self.cameras]
        states_list: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        qpos_14_list: list[np.ndarray] = []
        ctrl_14_list: list[np.ndarray] = []
        phase_texts: list[str] = []
        try:
            for t in range(env.config.max_steps):
                for cam_idx, (cam_name, cid) in enumerate(zip(self.cameras, cids)):
                    renderer.update_scene(env.data, camera=cam_name)
                    rgb = renderer.render().copy()
                    per_cam_frames[cam_idx].append(self.img_transform(Image.fromarray(rgb)))
                    per_cam_grays[cam_idx].append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))

                    renderer.enable_depth_rendering()
                    renderer.update_scene(env.data, camera=cam_name)
                    depth_m = renderer.render().astype(np.float32).copy()
                    renderer.disable_depth_rendering()
                    per_cam_depth[cam_idx].append(depth_m)

                    pose = np.eye(4, dtype=np.float64)
                    pose[:3, :3] = env.data.cam_xmat[cid].reshape(3, 3) @ MUJOCO_TO_OPENCV
                    pose[:3, 3] = env.data.cam_xpos[cid]
                    per_cam_poses[cam_idx].append(pose)

                qpos_14_list.append(env.data.qpos[act_qadr].astype(np.float32).copy())
                ctrl_14_list.append(env.data.ctrl[:14].astype(np.float32).copy())
                state_14 = np.concatenate(
                    [
                        env.data.qpos[env.left.qadr],
                        [env.data.ctrl[env.left.grip]],
                        env.data.qpos[env.right.qadr],
                        [env.data.ctrl[env.right.grip]],
                    ]
                ).astype(np.float32)
                states_list.append(
                    EmbodimentSlots.pack(state_14, "simulation_bc", self.cfg.state_dim)
                )

                elapsed = (t + 1) * env.config.policy_dt
                phase_texts.append(self.phase_description(elapsed, expert.times))
                target = expert.control_at(elapsed)
                action = np.clip(
                    (target - env.data.ctrl) / env.action_scale, -1.0, 1.0
                ).astype(np.float32)
                actions_list.append(
                    EmbodimentSlots.pack(action, "simulation_bc", self.cfg.action_dim)
                )
                _, _, done, truncated = env.step(action)
                if done or truncated:
                    break
        finally:
            renderer.close()

        tracks = self._build_tracks(rigs, per_cam_frames, per_cam_grays, per_cam_depth, per_cam_poses)
        return SimEpisode(
            tracks=tracks,
            states=np.stack(states_list),
            actions=np.stack(actions_list),
            qpos_14=np.stack(qpos_14_list),
            ctrl_14=np.stack(ctrl_14_list),
            phase_texts=phase_texts,
            policy_dt=float(env.config.policy_dt),
            action_scale=env.action_scale.astype(np.float32).copy(),
        )

    def _build_tracks(
        self,
        rigs: list[CameraRig],
        per_cam_frames: list[list[torch.Tensor]],
        per_cam_grays: list[list[np.ndarray]],
        per_cam_depth: list[list[np.ndarray]],
        per_cam_poses: list[list[np.ndarray]],
    ) -> list[SimCameraTrack]:
        tracks: list[SimCameraTrack] = []
        for cam_idx, rig in enumerate(rigs):
            depth_ep = np.stack(per_cam_depth[cam_idx], axis=0)
            focal_px = np.full(
                len(per_cam_depth[cam_idx]), float(rig.intrinsics[0][0]), dtype=np.float64
            )
            normal_ep = self.normals.estimate(depth_ep, focal_px)
            valid_ep = np.isfinite(depth_ep) & (depth_ep > MIN_DEPTH_M) & (depth_ep < MAX_DEPTH_M)
            valid_ep &= np.isfinite(normal_ep).all(axis=-1)
            cam_pose_arr = np.stack(per_cam_poses[cam_idx], axis=0)
            calibration = (
                SimulatorCalibration.from_poses(np.asarray(rig.intrinsics), cam_pose_arr)
                if self.cfg.camera_source != "none"
                else None
            )
            tracks.append(
                SimCameraTrack(
                    frames=per_cam_frames[cam_idx],
                    grays=per_cam_grays[cam_idx],
                    depth=depth_ep,
                    normal=normal_ep,
                    valid=valid_ep,
                    cam_poses=cam_pose_arr,
                    calibration=calibration,
                )
            )
        return tracks
