"""Mid-training Behavior Cloning (BC) dataset generated directly from MuJoCo simulation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader

from Halo_VLA.camera import CameraCalibration, SimulatorCalibration
from Halo_VLA.data_gen.geometry.depth_normal_estimator import DepthNormalEstimator
from Halo_VLA.data_gen.geometry_encoding import MAX_DEPTH_M, MIN_DEPTH_M, encode_depth
from Halo_VLA.dataloader.eo_dataset import eo_collate_fn
from Halo_VLA.dataloader.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.dataloader.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Halo_VLA.models.kinematics import CameraRig, KinematicTree
from Halo_VLA.models.kinematics.camera_rig import MUJOCO_TO_OPENCV
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Halo_VLA.simulation.tasks.hurdle_transfer_expert import HurdleTransferExpert
from Halo_VLA.simulation.tasks.sim_task_suite import SimTaskSpec, SimTaskSuite
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig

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
                states_list.append(self._fit_vector(state_14, self.cfg.state_dim))

                elapsed = (t + 1) * env.config.policy_dt
                phase_texts.append(self._phase_description(elapsed, expert.times))
                target = expert.control_at(elapsed)
                action = np.clip((target - env.data.ctrl) / env.action_scale, -1.0, 1.0).astype(np.float32)
                actions_list.append(self._fit_vector(action, self.cfg.action_dim))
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
        )

    def _quantize_actions(self, act_seq: np.ndarray) -> np.ndarray:
        scaled = np.clip((act_seq + 1.0) * 0.5, 0.0, 1.0)
        return np.clip(np.round(scaled * (self.cfg.action_token_bins - 1)), 0, self.cfg.action_token_bins - 1).astype(np.int64)

    def _build_phase_text(self, task: str, phase: str, num_images: int, action_text: str = "") -> tuple[str, str]:
        img_tags = " ".join([self._image_tok] * num_images)
        user_body = (
            f"{img_tags} {self._state_tok} Task: {task}\n"
            "Predict the future geometry, camera motion, visual rollout, and next action."
        )
        wv_tokens = self._world_video_tok * self.cfg.num_predict_frames
        assistant_body = f"Step plan: {phase}\n{wv_tokens}{self._action_tok}{action_text}"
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

        ep_idx = 0
        while limit is None or yielded < limit:
            task_spec = (
                self._task_suite[ep_idx % len(self._task_suite)]
                if self._task_suite
                else None
            )
            task = task_spec.instruction if task_spec is not None else default_task
            ep = self._rollout_expert_episode(self.cfg.seed + ep_idx, task_spec=task_spec)
            ep_idx += 1
            pred_tracks = [ep.tracks[idx] for idx in pred_indices]
            primary = pred_tracks[0]
            length = len(primary.frames)
            flow_caches = [{} for _ in pred_tracks]

            def clamp(idx: int) -> int:
                return max(0, min(idx, length - 1))

            anchors = list(range(0, length, stride)) if not self.cfg.all_moments else list(range(length))
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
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

                moments = [t, *fut_idx_cam]
                q_moments = ep.qpos_14[moments]
                ctrl_moments = ep.ctrl_14[moments]
                offsets_fut = (ctrl_moments[1:] - q_moments[1:]) - (ctrl_moments[0:1] - q_moments[0:1])
                depth_now = np.clip(np.nan_to_num(primary.depth[t], nan=1.0), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float32)

                act_idxs = [clamp(t + k) for k in range(self.cfg.action_horizon)]
                act_slice = ep.actions[act_idxs]
                actions = torch.from_numpy(act_slice.copy())
                action_mask = torch.tensor(
                    [1 if t + k < length else 0 for k in range(self.cfg.action_horizon)],
                    dtype=torch.long,
                )
                state_t = torch.from_numpy(ep.states[t : t + 1].copy())

                action_text = ""
                if self.action_vocab is not None:
                    steps = self.cfg.action_token_steps or self.cfg.action_horizon
                    tok_bins = self._quantize_actions(act_slice[:steps])
                    action_text = self.action_vocab.text(tok_bins)

                user_body, asst_body = self._build_phase_text(task, ep.phase_texts[t], images.size(0), action_text)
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
                    "future_valid": torch.from_numpy(fut_valid[:, None].astype(np.float32)),
                    "future_optical_flow": torch.from_numpy(opt_flow),
                    "future_ego_motion": torch.from_numpy(ego_motion),
                    "depth_now": torch.from_numpy(depth_now[None, None, :, :]),
                    "joint_states": torch.from_numpy(q_moments),
                    "joint_offsets": torch.from_numpy(offsets_fut.astype(np.float32)),
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "actions": actions,
                    "action_mask": action_mask,
                    "states": state_t,
                    "state_mask": torch.ones(1, dtype=torch.long),
                    "num_images": images.size(0),
                    "pad_token_id": self.pad_token_id,
                }
                yielded += 1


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
    frame_stride: int = 5,
    action_horizon: int = 16,
    max_samples: int | None = 500,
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
        frame_stride=frame_stride,
        action_horizon=action_horizon,
        max_samples=max_samples,
        action_tokens=action_tokens,
        action_token_bins=action_token_bins,
        action_token_steps=action_token_steps,
        camera_source=camera_source,
        seed=seed,
        prompt_template=prompt_template,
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
