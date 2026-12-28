"""Mid-training Behavior Cloning (BC) dataset generated directly from MuJoCo simulation."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader

from Halo_VLA.data.camera import CameraCalibration, SimulatorCalibration
from Halo_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Halo_VLA.data.datasets.eo_dataset import eo_collate_fn
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Halo_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Halo_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Halo_VLA.data.generation.geometry_encoding import (
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    depth_to_display,
    encode_depth,
)
from Halo_VLA.nn.blocks.kinematics import CameraRig, KinematicTree
from Halo_VLA.nn.blocks.kinematics.camera_rig import MUJOCO_TO_OPENCV
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig
from Halo_VLA.simulation.tasks.hurdle_transfer_expert import HurdleTransferExpert
from Halo_VLA.simulation.tasks.sim_task_suite import SimTaskSpec, SimTaskSuite

_PHASE_DESCRIPTIONS: tuple[str, ...] = (
    "Move both ALOHA arms symmetrically into ready position beside the orange bar.",
    "Approach both ends of the orange bar with open grippers.",
    "Close both grippers firmly around the ends of the orange bar.",
    "Lift the orange bar vertically above the dark start stand.",
    "Carry the lifted orange bar horizontally toward the goal stand.",
    "Lower the orange bar directly onto the top of the goal stand.",
    "Open both grippers to release the orange bar onto the goal stand.",
    "Retract both arms clear of the orange bar on the goal stand.",
)


@dataclass
class _SimCameraTrack:
    """Per-camera rendered frames, geometry, poses, and calibration for one episode."""

    frames: list[torch.Tensor]
    grays: list[np.ndarray]
    depth: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    cam_poses: np.ndarray
    calibration: CameraCalibration | None = None


@dataclass
class _SimEpisode:
    """Rendered frames, geometry, camera poses, kinematics, and expert controls of one episode."""

    tracks: list[_SimCameraTrack]
    states: np.ndarray
    actions: np.ndarray
    qpos_14: np.ndarray
    ctrl_14: np.ndarray
    phase_texts: list[str]
    policy_dt: float = 0.1
    action_scale: np.ndarray | None = None


class SimulationBCDataset(StreamingRobotDataset):
    """Generates expert MuJoCo ALOHA manipulation demonstrations on the fly for mid-training BC.

    Produces visual history/future windows, exact MuJoCo metric depth, edge-aware surface normals,
    dense 2-D optical flow, 6-DoF camera ego-motion, joint kinematics for depth-action consistency,
    14-DoF states/actions, phase-aware language captions, and optional discrete ``<act_*>`` tokens.
    """

    CAMERA_NAME = "overhead_cam"

    def __init__(
        self,
        config: HFStreamingConfig,
        tokenizer: Any = None,
        sim_episodes: int = 8,
        cameras: tuple[str, ...] = ("overhead_cam",),
        predict_cameras: tuple[str, ...] | None = None,
        task_kind: str = "transfer",
        num_tasks: int = 50,
    ) -> None:
        super().__init__(config, tokenizer=tokenizer)
        self.sim_episodes = max(1, sim_episodes)
        self.cameras = tuple(cameras) or (self.CAMERA_NAME,)
        pred_cams = tuple(predict_cameras) if predict_cameras else self.cameras
        self.predict_cam_indices = tuple(
            self.cameras.index(name) for name in pred_cams if name in self.cameras
        ) or (0,)
        self.task_kind = task_kind
        self.num_tasks = num_tasks
        self._task_suite: list[SimTaskSpec] = (
            SimTaskSuite.subset(num_tasks) if task_kind == "multi_task" else []
        )
        self._normals = DepthNormalEstimator()
        self._episode_cache: dict[int, _SimEpisode] = {}

    @staticmethod
    def compute_gt_chunk(
        ctrl_14: np.ndarray,
        action_scale: np.ndarray | None,
        anchor: int,
        dt_steps: float,
        chunk_len: int,
        action_dim: int,
        *,
        embodiment: str = "simulation_bc",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute interpolated ``[chunk_len, action_dim]`` normalized delta chunk and validity mask."""
        length = max(1, len(ctrl_14))
        base_scale = action_scale if action_scale is not None else np.ones(14, dtype=np.float32)
        eff_scale = np.maximum(base_scale * max(float(dt_steps), 1e-6), 1e-8)

        def _ctrl_at(pos: float) -> np.ndarray:
            pos_c = min(max(0.0, pos), float(length - 1))
            lo = int(math.floor(pos_c))
            hi = min(lo + 1, length - 1)
            w = pos_c - lo
            return (1.0 - w) * ctrl_14[lo] + w * ctrl_14[hi]

        act_slice = np.empty((chunk_len, action_dim), dtype=np.float32)
        valid = np.empty(chunk_len, dtype=np.int64)
        for k in range(chunk_len):
            pos0 = anchor + k * dt_steps
            pos1 = anchor + (k + 1) * dt_steps
            delta_14 = np.clip((_ctrl_at(pos1) - _ctrl_at(pos0)) / eff_scale, -1.0, 1.0).astype(np.float32)
            act_slice[k] = EmbodimentSlots.pack(delta_14, embodiment, action_dim)
            valid[k] = 1 if pos0 <= (length - 1) + 1e-6 else 0
        return act_slice, valid

    @staticmethod
    def consistency_metadata(
        img_size: int, cameras: tuple[str, ...] = ("overhead_cam",)
    ) -> tuple[KinematicTree, list[CameraRig], torch.Tensor]:
        """Return ``(KinematicTree, list[CameraRig], action_scale)`` matching :class:`BimanualEnv`."""
        env = BimanualEnv(SceneConfig(), EnvConfig())
        m = env.model
        joint_names = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]
        tree = KinematicTree.from_mujoco(m, env.data, joint_names)
        rigs = [CameraRig.from_mujoco(m, name, name, img_size) for name in cameras]
        scale = torch.from_numpy(env.action_scale.astype(np.float32))
        return tree, rigs, scale

    @staticmethod
    def _phase_description(elapsed_s: float, waypoint_times: list[float]) -> str:
        for idx in range(len(waypoint_times) - 1):
            if elapsed_s <= waypoint_times[idx + 1]:
                return _PHASE_DESCRIPTIONS[min(idx, len(_PHASE_DESCRIPTIONS) - 1)]
        return _PHASE_DESCRIPTIONS[-1]

    @staticmethod
    def _se3_twist(pose_prev: np.ndarray, pose_curr: np.ndarray) -> np.ndarray:
        """Relative 6-DoF SE(3) twist ``[dx, dy, dz, rx, ry, rz]`` between two camera poses."""
        import cv2

        rel = np.linalg.inv(pose_prev) @ pose_curr
        trans = rel[:3, 3]
        rvec, _ = cv2.Rodrigues(rel[:3, :3])
        return np.concatenate([trans, rvec.reshape(3)]).astype(np.float32)

    @staticmethod
    def _optical_flow(
        prev_gray: np.ndarray, curr_gray: np.ndarray, cache: dict[tuple[int, int], np.ndarray], key: tuple[int, int]
    ) -> np.ndarray:
        cached = cache.get(key)
        if cached is not None:
            return cached
        h, w = prev_gray.shape[:2]
        if key[0] == key[1]:
            out = np.zeros((2, h, w), dtype=np.float32)
        else:
            import cv2

            raw = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            out = np.stack([raw[..., 0] / max(w, 1), raw[..., 1] / max(h, 1)], axis=0).astype(np.float32)
        cache[key] = out
        return out

    def _rollout_expert_episode(
        self, seed: int, task_spec: SimTaskSpec | None = None
    ) -> _SimEpisode:
        if task_spec is not None:
            scene = task_spec.scene
            env = BimanualEnv(scene, EnvConfig())
            env.reset(np.random.default_rng(seed))
            expert = ScriptedExpert(env, env.start_offset, lift_height=task_spec.lift_height)
        else:
            scene = SceneConfig(hurdle_height=0.16) if self.task_kind == "hurdle_transfer" else SceneConfig()
            env = BimanualEnv(scene, EnvConfig())
            env.reset(np.random.default_rng(seed))
            expert = (
                HurdleTransferExpert(env, env.start_offset)
                if self.task_kind == "hurdle_transfer"
                else ScriptedExpert(env, env.start_offset)
            )
        renderer = mujoco.Renderer(env.model, self.cfg.img_size, self.cfg.img_size)
        cids = [env.model.camera(name).id for name in self.cameras]
        rigs = [CameraRig.from_mujoco(env.model, name, name, self.cfg.img_size) for name in self.cameras]
        act_qadr = [int(env.model.joint(int(env.model.actuator_trnid[i, 0])).qposadr[0]) for i in range(env.model.nu)]

        import cv2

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

                q14 = env.data.qpos[act_qadr].astype(np.float32).copy()
                c14 = env.data.ctrl[:14].astype(np.float32).copy()
                qpos_14_list.append(q14)
                ctrl_14_list.append(c14)

                state_14 = np.concatenate(
                    [
                        env.data.qpos[env.left.qadr],
                        [env.data.ctrl[env.left.grip]],
                        env.data.qpos[env.right.qadr],
                        [env.data.ctrl[env.right.grip]],
                    ]
                ).astype(np.float32)
                states_list.append(EmbodimentSlots.pack(state_14, "simulation_bc", self.cfg.state_dim))

                elapsed = (t + 1) * env.config.policy_dt
                phase_texts.append(self._phase_description(elapsed, expert.times))
                target = expert.control_at(elapsed)
                action = np.clip((target - env.data.ctrl) / env.action_scale, -1.0, 1.0).astype(np.float32)
                actions_list.append(EmbodimentSlots.pack(action, "simulation_bc", self.cfg.action_dim))
                _, _, done, truncated = env.step(action)
                if done or truncated:
                    break
        finally:
            renderer.close()

        tracks: list[_SimCameraTrack] = []
        for cam_idx, rig in enumerate(rigs):
            depth_ep = np.stack(per_cam_depth[cam_idx], axis=0)
            focal_px = np.full(len(per_cam_depth[cam_idx]), float(rig.intrinsics[0][0]), dtype=np.float64)
            normal_ep = self._normals.estimate(depth_ep, focal_px)
            valid_ep = np.isfinite(depth_ep) & (depth_ep > MIN_DEPTH_M) & (depth_ep < MAX_DEPTH_M)
            valid_ep &= np.isfinite(normal_ep).all(axis=-1)
            cam_pose_arr = np.stack(per_cam_poses[cam_idx], axis=0)
            calibration = (
                SimulatorCalibration.from_poses(np.asarray(rig.intrinsics), cam_pose_arr)
                if self.cfg.camera_source != "none"
                else None
            )
            tracks.append(
                _SimCameraTrack(
                    frames=per_cam_frames[cam_idx],
                    grays=per_cam_grays[cam_idx],
                    depth=depth_ep,
                    normal=normal_ep,
                    valid=valid_ep,
                    cam_poses=cam_pose_arr,
                    calibration=calibration,
                )
            )
        return _SimEpisode(
            tracks=tracks,
            states=np.stack(states_list),
            actions=np.stack(actions_list),
            qpos_14=np.stack(qpos_14_list),
            ctrl_14=np.stack(ctrl_14_list),
            phase_texts=phase_texts,
            policy_dt=float(env.config.policy_dt),
            action_scale=env.action_scale.astype(np.float32).copy(),
        )

    def _quantize_actions(self, act_seq: np.ndarray) -> np.ndarray:
        scaled = np.clip((act_seq + 1.0) * 0.5, 0.0, 1.0)
        return np.clip(np.round(scaled * (self.cfg.action_token_bins - 1)), 0, self.cfg.action_token_bins - 1).astype(np.int64)

    def _build_phase_text(
        self, task: str, phase: str, num_images: int, action_text: str = "", num_states: int = 1
    ) -> tuple[str, str]:
        per_cam = max(1, num_images // max(1, len(self.cameras)))
        img_tags = self.prompt_template.format_camera_tokens(
            self.cameras, per_cam, self._image_tok
        )
        state_tags = " ".join([self._state_tok] * max(1, num_states))
        user_body = (
            f"{img_tags} {state_tags} Task: {task}\n"
            "Predict the future geometry, camera motion, visual rollout, and next action."
        )
        wv_per_frame = max(1, int(getattr(self.cfg, "num_world_tokens_per_frame", 1)))
        n_act_q = max(1, int(getattr(self.cfg, "num_action_query_tokens", 1)))
        wv_tokens = self._world_video_tok * (self.cfg.num_predict_frames * wv_per_frame)
        act_tokens = self._action_tok * n_act_q
        assistant_body = f"Step plan: {phase}\n{wv_tokens}{act_tokens}{action_text}"
        return user_body, assistant_body

    def __iter__(self) -> Iterator[dict[str, Any]]:
        logger.info("generating simulation BC mid-training demonstrations (seed base {})", self.cfg.seed)
        yielded = 0
        limit = self.cfg.max_samples
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        pred_indices = self.predict_cam_indices
        num_pred_cams = len(pred_indices)
        per_cam_fut = max(1, p // num_pred_cams)
        default_task = (
            "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, and place it on the goal stand."
            if self.task_kind == "hurdle_transfer"
            else "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."
        )

        ep_limit = getattr(self.cfg, "max_episodes", None)
        ep_idx = 0
        while limit is None or yielded < limit:
            slot_idx = (ep_idx % max(1, int(ep_limit))) if ep_limit is not None else ep_idx
            task_spec = (
                self._task_suite[slot_idx % len(self._task_suite)]
                if self._task_suite
                else None
            )
            task = task_spec.instruction if task_spec is not None else default_task
            if ep_limit is not None and slot_idx in self._episode_cache:
                ep = self._episode_cache[slot_idx]
            else:
                ep = self._rollout_expert_episode(self.cfg.seed + slot_idx, task_spec=task_spec)
                if ep_limit is not None:
                    self._episode_cache[slot_idx] = ep
            ep_idx += 1
            pred_tracks = [ep.tracks[idx] for idx in pred_indices]
            primary = pred_tracks[0]
            length = len(primary.frames)
            flow_caches = [{} for _ in pred_tracks]

            def clamp(idx: int) -> int:
                return max(0, min(idx, length - 1))

            pred_h = getattr(self.cfg, "prediction_horizon_seconds", None)
            multi_state = bool(
                getattr(self.cfg, "history_horizon_seconds", None)
                and float(self.cfg.history_horizon_seconds) > 0
            )
            sampler = (
                HorizonWindowSampler(
                    fps=1.0 / max(1e-6, float(ep.policy_dt)),
                    prediction_horizon_seconds=float(pred_h),
                    history_horizon_seconds=getattr(self.cfg, "history_horizon_seconds", None),
                    stride_horizon_seconds=getattr(self.cfg, "stride_horizon_seconds", None),
                    num_sample_frames=n,
                    num_predict_frames=per_cam_fut,
                    action_horizon=self.cfg.action_horizon,
                    fallback_frame_stride=stride,
                )
                if pred_h is not None and pred_h > 0
                else None
            )
            if sampler is not None:
                anchors = sampler.anchors(length, require_full_horizon=False)
            else:
                anchors = list(range(0, length, stride)) if not self.cfg.all_moments else list(range(length))
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
                if sampler is not None:
                    hist_idx = sampler.history_indices(t, length)
                    fut_idx_cam = sampler.future_indices(t, length, num_frames=per_cam_fut)
                else:
                    hist_idx = [clamp(t - (n - 1 - j) * stride) for j in range(n)]
                    fut_idx_cam = [clamp(t + (j + 1) * stride) for j in range(per_cam_fut)]
                images = torch.stack([tr.frames[i] for tr in ep.tracks for i in hist_idx])
                future_frames = torch.stack([tr.frames[i] for tr in pred_tracks for i in fut_idx_cam])

                fut_depth = np.concatenate([tr.depth[fut_idx_cam] for tr in pred_tracks], axis=0)
                fut_valid = np.concatenate([tr.valid[fut_idx_cam] for tr in pred_tracks], axis=0)
                fut_norm = np.concatenate([tr.normal[fut_idx_cam] for tr in pred_tracks], axis=0)
                enc_depth = np.where(fut_valid, encode_depth(np.nan_to_num(fut_depth, nan=1.0)), 0.0)
                geom = np.concatenate(
                    [enc_depth[:, None, :, :], np.where(fut_valid[:, None], fut_norm.transpose(0, 3, 1, 2), 0.0)],
                    axis=1,
                ).astype(np.float32)

                prev_seq = [t, *fut_idx_cam[:-1]]
                opt_flow = np.stack(
                    [
                        self._optical_flow(tr.grays[a], tr.grays[b], cache, (a, b))
                        for tr, cache in zip(pred_tracks, flow_caches)
                        for a, b in zip(prev_seq, fut_idx_cam)
                    ],
                    axis=0,
                )
                ego_motion = np.stack(
                    [
                        self._se3_twist(tr.cam_poses[a], tr.cam_poses[b])
                        for tr in pred_tracks
                        for a, b in zip(prev_seq, fut_idx_cam)
                    ],
                    axis=0,
                )
                all_cam_ego_motion = np.stack(
                    [
                        np.stack(
                            [self._se3_twist(tr.cam_poses[a], tr.cam_poses[b]) for a, b in zip(prev_seq, fut_idx_cam)],
                            axis=0,
                        )
                        for tr in ep.tracks
                    ],
                    axis=0,
                )

                moments = [t, *fut_idx_cam]
                q_moments = ep.qpos_14[moments]
                ctrl_moments = ep.ctrl_14[moments]
                offsets_fut = (ctrl_moments[1:] - q_moments[1:]) - (ctrl_moments[0:1] - q_moments[0:1])
                depth_now = np.clip(np.nan_to_num(primary.depth[t], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)
                enc_depth_now = np.concatenate(
                    [
                        encode_depth(np.clip(np.nan_to_num(tr.depth[t], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M))[None]
                        for tr in pred_tracks
                        for _ in fut_idx_cam
                    ],
                    axis=0,
                ).astype(np.float32)
                depth_residual = np.where(fut_valid, enc_depth - enc_depth_now, 0.0)[:, None, :, :].astype(np.float32)

                if sampler is not None:
                    dt_steps = sampler.pred_frames / max(1, self.cfg.action_horizon)
                    act_slice, act_valid_arr = self.compute_gt_chunk(
                        ep.ctrl_14,
                        ep.action_scale,
                        t,
                        dt_steps,
                        self.cfg.action_horizon,
                        self.cfg.action_dim,
                    )
                    actions = torch.from_numpy(act_slice)
                    action_mask = torch.from_numpy(act_valid_arr).long()
                else:
                    act_idxs = [clamp(t + k) for k in range(self.cfg.action_horizon)]
                    act_slice = ep.actions[act_idxs]
                    actions = torch.from_numpy(act_slice.copy())
                    action_mask = torch.tensor(
                        [1 if t + k < length else 0 for k in range(self.cfg.action_horizon)],
                        dtype=torch.long,
                    )
                if multi_state:
                    state_t = torch.from_numpy(ep.states[hist_idx].copy())
                    state_mask = torch.ones(len(hist_idx), dtype=torch.long)
                    num_states = len(hist_idx)
                else:
                    state_t = torch.from_numpy(ep.states[t : t + 1].copy())
                    state_mask = torch.ones(1, dtype=torch.long)
                    num_states = 1

                action_text = ""
                if self.action_vocab is not None:
                    steps = self.cfg.action_token_steps or self.cfg.action_horizon
                    tok_bins = self._quantize_actions(act_slice[:steps])
                    action_text = self.action_vocab.text(tok_bins)

                user_body, asst_body = self._build_phase_text(
                    task, ep.phase_texts[t], images.size(0), action_text, num_states=num_states
                )
                input_ids, attention_mask, labels = self._tokenise(user_body, asst_body)
                camera = {}
                if all(tr.calibration is not None for tr in ep.tracks):
                    camera = {
                        "intrinsics": torch.cat(
                            [tr.calibration.intrinsics.expand(len(hist_idx), 3, 3) for tr in ep.tracks],
                            dim=0,
                        ).clone(),
                        "cam_to_ego": torch.cat(
                            [tr.calibration.cam_to_ego[hist_idx] for tr in ep.tracks],
                            dim=0,
                        ),
                    }
                yield {
                    **camera,
                    "images": images,
                    "future_frames": future_frames,
                    "future_geometry": torch.from_numpy(geom),
                    "future_depth_residual": torch.from_numpy(depth_residual),
                    "future_valid": torch.from_numpy(fut_valid[:, None].astype(np.float32)),
                    "future_optical_flow": torch.from_numpy(opt_flow),
                    "future_ego_motion": torch.from_numpy(ego_motion),
                    "future_all_camera_ego_motion": torch.from_numpy(all_cam_ego_motion),
                    "depth_now": torch.from_numpy(depth_now[None, None, :, :]),
                    "joint_states": torch.from_numpy(q_moments),
                    "joint_offsets": torch.from_numpy(offsets_fut.astype(np.float32)),
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "actions": actions,
                    "action_mask": action_mask,
                    "action_dim_mask": EmbodimentSlots.mask("simulation_bc", self.cfg.action_dim),
                    "states": state_t,
                    "state_mask": state_mask,
                    "num_images": images.size(0),
                    "pad_token_id": self.pad_token_id,
                }
                yielded += 1

    def sample_episode(self, max_frames: int = 150, episode_index: int = 0) -> dict[str, Any] | None:
        """Return full-episode RGB frames, colour-coded GT depth, states, and expert controls."""
        task_spec = (
            self._task_suite[episode_index % len(self._task_suite)]
            if self._task_suite
            else None
        )
        ep = self._episode_cache.get(episode_index)
        if ep is None:
            ep = self._rollout_expert_episode(self.cfg.seed + episode_index, task_spec=task_spec)
            if getattr(self.cfg, "max_episodes", None) is not None:
                self._episode_cache[episode_index] = ep
        primary = ep.tracks[self.predict_cam_indices[0]]
        end = min(len(primary.frames), max(1, int(max_frames)))
        mean = torch.tensor(self.cfg.img_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self.cfg.img_std, dtype=torch.float32).view(1, 3, 1, 1)
        seq = torch.stack(primary.frames[:end], dim=0).cpu().float()
        rgb_px = (seq * std + mean).clamp(0.0, 1.0)
        rgb_frames = [(f.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8) for f in rgb_px]

        enc_depth = encode_depth(np.nan_to_num(primary.depth[:end], nan=1.0))
        enc_depth = np.where(primary.valid[:end], enc_depth, 0.0).astype(np.float32)
        depth_disp = depth_to_display(
            torch.from_numpy(enc_depth[:, None, :, :]), self.cfg.img_mean, self.cfg.img_std
        )
        depth_px = (depth_disp.cpu().float() * std + mean).clamp(0.0, 1.0)
        depth_frames = [(f.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8) for f in depth_px]

        default_task = (
            "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, and place it on the goal stand."
            if self.task_kind == "hurdle_transfer"
            else "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."
        )
        return {
            "frames": rgb_frames,
            "depth_frames": depth_frames,
            "states": ep.states[:end].copy(),
            "actions": ep.actions[:end].copy(),
            "ctrl_14": ep.ctrl_14[:end].copy(),
            "action_scale": ep.action_scale.copy() if ep.action_scale is not None else np.ones(14, dtype=np.float32),
            "action_dim_mask": EmbodimentSlots.mask("simulation_bc", self.cfg.action_dim).numpy(),
            "instruction": task_spec.instruction if task_spec is not None else default_task,
            "task": self.task_kind,
            "dataset_label": f"simulation_bc ({self.task_kind})",
            "fps": max(1, int(round(1.0 / max(1e-6, float(ep.policy_dt))))),
        }


def build_simulation_bc_dataloader(
    *,
    batch_size: int = 4,
    tokenizer: Any = None,
    img_size: int = 224,
    max_seq_len: int = 400,
    action_dim: int = 14,
    state_dim: int = 14,
    num_sample_frames: int = 3,
    num_predict_frames: int = 5,
    num_world_tokens_per_frame: int = 1,
    num_action_query_tokens: int = 1,
    frame_stride: int = 5,
    prediction_horizon_seconds: float | None = None,
    history_horizon_seconds: float | None = None,
    stride_horizon_seconds: float | None = None,
    action_horizon: int = 16,
    max_samples: int | None = 500,
    max_episodes: int | None = None,
    action_tokens: bool = True,
    action_token_bins: int = 256,
    action_token_steps: int | None = None,
    camera_source: str = "auto",
    cameras: tuple[str, ...] = ("overhead_cam",),
    predict_cameras: tuple[str, ...] | None = None,
    task_kind: str = "transfer",
    num_tasks: int = 50,
    seed: int = 42,
    prompt_template: str = "auto",
    system_prompt: str | None = None,
    llm_backbone: str | None = None,
) -> DataLoader:
    """Build a MuJoCo ALOHA Behavior Cloning ``DataLoader`` for mid-training."""
    cfg = HFStreamingConfig(
        img_size=img_size,
        max_seq_len=max_seq_len,
        action_dim=action_dim,
        state_dim=state_dim,
        num_sample_frames=num_sample_frames,
        num_predict_frames=num_predict_frames,
        num_world_tokens_per_frame=num_world_tokens_per_frame,
        num_action_query_tokens=num_action_query_tokens,
        frame_stride=frame_stride,
        prediction_horizon_seconds=prediction_horizon_seconds,
        history_horizon_seconds=history_horizon_seconds,
        stride_horizon_seconds=stride_horizon_seconds,
        action_horizon=action_horizon,
        max_samples=max_samples,
        max_episodes=max_episodes,
        action_tokens=action_tokens,
        action_token_bins=action_token_bins,
        action_token_steps=action_token_steps,
        camera_source=camera_source,
        seed=seed,
        prompt_template=prompt_template,
        system_prompt=system_prompt,
        llm_backbone=llm_backbone,
    )
    return DataLoader(
        SimulationBCDataset(
            cfg,
            tokenizer=tokenizer,
            cameras=cameras,
            predict_cameras=predict_cameras,
            task_kind=task_kind,
            num_tasks=num_tasks,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=eo_collate_fn,
    )
