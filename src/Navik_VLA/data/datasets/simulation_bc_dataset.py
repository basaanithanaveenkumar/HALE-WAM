"""Mid-training Behavior Cloning (BC) dataset generated directly from MuJoCo simulation."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.data.datasets.eo_dataset import eo_collate_fn
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.data.datasets.sim_bc_episode_collector import SimBCEpisodeCollector
from Navik_VLA.data.datasets.sim_bc_geometry_packer import SimBCGeometryPacker
from Navik_VLA.data.datasets.sim_bc_sample_builder import SimBCSampleBuilder
from Navik_VLA.data.datasets.sim_episode import SimEpisode
from Navik_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv
from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite
from Navik_VLA.simulation.tasks.sim_task_spec import SimTaskSpec
from Navik_VLA.simulation.tasks.sim_task_suite import SimTaskSuite


class SimulationBCDataset(StreamingRobotDataset):
    """Generates expert MuJoCo ALOHA manipulation demonstrations on the fly for mid-training BC."""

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
        self.embodiment = (
            "bimanual_panda" if task_kind in RoboEvalTaskSuite.SPECS else "simulation_bc"
        )
        self._task_suite: list[SimTaskSpec] = (
            SimTaskSuite.subset(num_tasks) if task_kind == "multi_task" else []
        )
        self._normals = DepthNormalEstimator()
        self._episode_cache: dict[int, SimEpisode] = {}
        self._collector = SimBCEpisodeCollector(
            self.cfg, self.cameras, self.task_kind, self.img_transform, self._normals
        )
        self._sample_builder = SimBCSampleBuilder(
            self.cfg, self.cameras, embodiment=self.embodiment
        )

    @staticmethod
    def compute_gt_chunk(
        ctrl_14: np.ndarray, action_scale: np.ndarray | None, anchor: int,
        dt_steps: float, chunk_len: int, action_dim: int, *, embodiment: str = "simulation_bc",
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
            pos0, pos1 = anchor + k * dt_steps, anchor + (k + 1) * dt_steps
            delta_14 = np.clip((_ctrl_at(pos1) - _ctrl_at(pos0)) / eff_scale, -1.0, 1.0).astype(np.float32)
            act_slice[k] = EmbodimentSlots.pack(delta_14, embodiment, action_dim)
            valid[k] = 1 if pos0 <= (length - 1) + 1e-6 else 0
        return act_slice, valid

    @staticmethod
    def consistency_metadata(
        img_size: int,
        cameras: tuple[str, ...] = ("overhead_cam",),
        task_kind: str = "transfer",
    ) -> tuple[KinematicTree, list[CameraRig], torch.Tensor]:
        """Return ``(KinematicTree, list[CameraRig], action_scale)`` matching the active MuJoCo env."""
        if task_kind in RoboEvalTaskSuite.SPECS:
            env = BimanualPandaEnv(task_family=task_kind)
            joint_names = [
                env.model.joint(int(q_idx)).name
                for q_idx in [
                    next(
                        (
                            jid
                            for jid in range(env.model.njnt)
                            if int(env.model.jnt_qposadr[jid]) == int(adr)
                        ),
                        0,
                    )
                    for adr in env._arm_qadr
                ]
            ]
            tree = KinematicTree.from_mujoco(env.model, env.data, joint_names)
            rigs = [CameraRig.from_mujoco(env.model, name, name, img_size) for name in cameras]
            return tree, rigs, torch.from_numpy(env.action_scale.astype(np.float32))
        env = BimanualEnv(SceneConfig(), EnvConfig())
        joint_names = [env.model.joint(int(env.model.actuator_trnid[i, 0])).name for i in range(env.model.nu)]
        tree = KinematicTree.from_mujoco(env.model, env.data, joint_names)
        rigs = [CameraRig.from_mujoco(env.model, name, name, img_size) for name in cameras]
        return tree, rigs, torch.from_numpy(env.action_scale.astype(np.float32))

    _phase_description = staticmethod(SimBCEpisodeCollector.phase_description)
    _se3_twist = staticmethod(SimBCGeometryPacker.se3_twist)
    _optical_flow = staticmethod(SimBCGeometryPacker.optical_flow)

    def _rollout_expert_episode(self, seed: int, task_spec: SimTaskSpec | None = None) -> SimEpisode:
        return self._collector.rollout_episode(seed, task_spec=task_spec)

    def _quantize_actions(self, act_seq: np.ndarray) -> np.ndarray:
        return self._sample_builder.quantize_actions(act_seq)

    def _build_phase_text(
        self, task: str, phase: str, num_images: int, action_text: str = "", num_states: int = 1
    ) -> tuple[str, str]:
        return self._sample_builder.build_phase_text(
            self.prompt_template, self._image_tok, self._state_tok,
            self._world_video_tok, self._action_tok,
            task, phase, num_images, action_text=action_text, num_states=num_states,
        )

    def _default_task(self) -> str:
        if self.task_kind in RoboEvalTaskSuite.SPECS:
            return RoboEvalTaskSuite.get_spec(self.task_kind).default_instruction
        if self.task_kind == "hurdle_transfer":
            return "Grasp the orange bar with both ALOHA arms, lift it cleanly over the central hurdle, and place it on the goal stand."
        return "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."

    def __iter__(self) -> Iterator[dict[str, Any]]:
        logger.info("generating simulation BC mid-training demonstrations (seed base {})", self.cfg.seed)
        yielded, limit = 0, self.cfg.max_samples
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        per_cam_fut = max(1, p // len(self.predict_cam_indices))
        default_task, ep_limit, ep_idx = self._default_task(), getattr(self.cfg, "max_episodes", None), 0
        pred_h = getattr(self.cfg, "prediction_horizon_seconds", None)
        multi_state = bool(getattr(self.cfg, "history_horizon_seconds", None) and float(self.cfg.history_horizon_seconds) > 0)
        while limit is None or yielded < limit:
            slot_idx = (ep_idx % max(1, int(ep_limit))) if ep_limit is not None else ep_idx
            task_spec = self._task_suite[slot_idx % len(self._task_suite)] if self._task_suite else None
            task = task_spec.instruction if task_spec is not None else default_task
            if ep_limit is not None and slot_idx in self._episode_cache:
                ep = self._episode_cache[slot_idx]
            else:
                ep = self._rollout_expert_episode(self.cfg.seed + slot_idx, task_spec=task_spec)
                if ep_limit is not None:
                    self._episode_cache[slot_idx] = ep
            ep_idx += 1
            pred_tracks = [ep.tracks[idx] for idx in self.predict_cam_indices]
            length, flow_caches = len(pred_tracks[0].frames), [{} for _ in pred_tracks]
            sampler = (
                HorizonWindowSampler(
                    fps=1.0 / max(1e-6, float(ep.policy_dt)),
                    prediction_horizon_seconds=float(pred_h),
                    history_horizon_seconds=getattr(self.cfg, "history_horizon_seconds", None),
                    stride_horizon_seconds=getattr(self.cfg, "stride_horizon_seconds", None),
                    num_sample_frames=n, num_predict_frames=per_cam_fut,
                    action_horizon=self.cfg.action_horizon, fallback_frame_stride=stride,
                )
                if pred_h is not None and pred_h > 0
                else None
            )
            anchors = (
                sampler.anchors(length, require_full_horizon=False)
                if sampler is not None
                else (list(range(0, length, stride)) if not self.cfg.all_moments else list(range(length)))
            )
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
                hist_idx = sampler.history_indices(t, length) if sampler else [max(0, min(t - (n - 1 - j) * stride, length - 1)) for j in range(n)]
                fut_idx_cam = sampler.future_indices(t, length, num_frames=per_cam_fut) if sampler else [max(0, min(t + (j + 1) * stride, length - 1)) for j in range(per_cam_fut)]
                yield self._sample_builder.build_sample(
                    ep=ep, pred_tracks=pred_tracks, flow_caches=flow_caches, t=t,
                    hist_idx=hist_idx, fut_idx_cam=fut_idx_cam, sampler=sampler,
                    multi_state=multi_state, task=task, compute_gt_chunk=self.compute_gt_chunk,
                    action_vocab=self.action_vocab, format_prompt=self._build_phase_text,
                    tokenise=self._tokenise, pad_token_id=self.pad_token_id,
                )
                yielded += 1

    def sample_episode(self, max_frames: int = 150, episode_index: int = 0) -> dict[str, Any] | None:
        """Return full-episode RGB frames, colour-coded GT depth, states, and expert controls."""
        task_spec = self._task_suite[episode_index % len(self._task_suite)] if self._task_suite else None
        ep = self._episode_cache.get(episode_index)
        if ep is None:
            ep = self._rollout_expert_episode(self.cfg.seed + episode_index, task_spec=task_spec)
            if getattr(self.cfg, "max_episodes", None) is not None:
                self._episode_cache[episode_index] = ep
        primary = ep.tracks[self.predict_cam_indices[0]]
        end = min(len(primary.frames), max(1, int(max_frames)))
        return self._sample_builder.build_episode_summary(ep, primary, end, task_spec, self._default_task(), self.task_kind)


def build_simulation_bc_dataloader(
    *, batch_size: int = 4, tokenizer: Any = None, img_size: int = 224, max_seq_len: int = 400,
    action_dim: int = 14, state_dim: int = 14, num_sample_frames: int = 3, num_predict_frames: int = 5,
    num_world_tokens_per_frame: int = 1, num_action_query_tokens: int = 1, frame_stride: int = 5,
    prediction_horizon_seconds: float | None = None, history_horizon_seconds: float | None = None,
    stride_horizon_seconds: float | None = None, action_horizon: int = 16, max_samples: int | None = 500,
    max_episodes: int | None = None, action_tokens: bool = True, action_token_bins: int = 256,
    action_token_steps: int | None = None, camera_source: str = "auto",
    cameras: tuple[str, ...] = ("overhead_cam",), predict_cameras: tuple[str, ...] | None = None,
    task_kind: str = "transfer", num_tasks: int = 50, seed: int = 42,
    prompt_template: str = "auto", system_prompt: str | None = None, llm_backbone: str | None = None,
) -> DataLoader:
    """Build a MuJoCo ALOHA Behavior Cloning ``DataLoader`` for mid-training."""
    cfg = HFStreamingConfig(
        img_size=img_size, max_seq_len=max_seq_len, action_dim=action_dim, state_dim=state_dim,
        num_sample_frames=num_sample_frames, num_predict_frames=num_predict_frames,
        num_world_tokens_per_frame=num_world_tokens_per_frame, num_action_query_tokens=num_action_query_tokens,
        frame_stride=frame_stride, prediction_horizon_seconds=prediction_horizon_seconds,
        history_horizon_seconds=history_horizon_seconds, stride_horizon_seconds=stride_horizon_seconds,
        action_horizon=action_horizon, max_samples=max_samples, max_episodes=max_episodes,
        action_tokens=action_tokens, action_token_bins=action_token_bins,
        action_token_steps=action_token_steps, camera_source=camera_source, seed=seed,
        prompt_template=prompt_template, system_prompt=system_prompt, llm_backbone=llm_backbone,
    )
    ds = SimulationBCDataset(
        cfg, tokenizer=tokenizer, cameras=cameras, predict_cameras=predict_cameras,
        task_kind=task_kind, num_tasks=num_tasks,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=eo_collate_fn)
