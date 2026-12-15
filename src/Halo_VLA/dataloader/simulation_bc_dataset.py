"""Mid-training Behavior Cloning (BC) dataset generated directly from MuJoCo simulation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import mujoco
import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader

from Halo_VLA.dataloader.eo_dataset import eo_collate_fn
from Halo_VLA.dataloader.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.dataloader.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig


class SimulationBCDataset(StreamingRobotDataset):
    """Generates expert MuJoCo ALOHA manipulation demonstrations on the fly for mid-training BC.

    Produces visual history/future windows, 14-DoF proprioceptive states, 14-DoF delta/target
    expert actions, and optional discrete ``<act_*>`` action tokens.
    """

    def __init__(self, config: HFStreamingConfig, tokenizer: Any = None, sim_episodes: int = 8) -> None:
        super().__init__(config, tokenizer=tokenizer)
        self.sim_episodes = max(1, sim_episodes)

    def _rollout_expert_episode(self, seed: int) -> tuple[list[torch.Tensor], np.ndarray, np.ndarray]:
        env = BimanualEnv(SceneConfig(), EnvConfig())
        env.reset(np.random.default_rng(seed))
        expert = ScriptedExpert(env, env.start_offset)
        renderer = mujoco.Renderer(env.model, self.cfg.img_size, self.cfg.img_size)

        frames: list[torch.Tensor] = []
        states_list: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        try:
            for t in range(env.config.max_steps):
                renderer.update_scene(env.data, camera="overhead_cam")
                rgb = renderer.render().copy()
                frames.append(self.img_transform(Image.fromarray(rgb)))
                state_14 = np.concatenate(
                    [
                        env.data.qpos[env.left.qadr],
                        [env.data.ctrl[env.left.grip]],
                        env.data.qpos[env.right.qadr],
                        [env.data.ctrl[env.right.grip]],
                    ]
                ).astype(np.float32)
                states_list.append(self._fit_vector(state_14, self.cfg.state_dim))

                target = expert.control_at((t + 1) * env.config.policy_dt)
                action = np.clip((target - env.data.ctrl) / env.action_scale, -1.0, 1.0).astype(np.float32)
                actions_list.append(self._fit_vector(action, self.cfg.action_dim))
                _, _, done, truncated = env.step(action)
                if done or truncated:
                    break
        finally:
            renderer.close()

        return frames, np.stack(states_list), np.stack(actions_list)

    def _quantize_actions(self, act_seq: np.ndarray) -> np.ndarray:
        scaled = np.clip((act_seq + 1.0) * 0.5, 0.0, 1.0)
        return np.clip(np.round(scaled * (self.cfg.action_token_bins - 1)), 0, self.cfg.action_token_bins - 1).astype(np.int64)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        logger.info("generating simulation BC mid-training demonstrations (seed base {})", self.cfg.seed)
        yielded = 0
        limit = self.cfg.max_samples
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        task = "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal stand."

        ep_idx = 0
        while limit is None or yielded < limit:
            frames, states_all, actions_all = self._rollout_expert_episode(self.cfg.seed + ep_idx)
            ep_idx += 1
            length = len(frames)

            def clamp(idx: int) -> int:
                return max(0, min(idx, length - 1))

            anchors = list(range(0, length, stride)) if not self.cfg.all_moments else list(range(length))
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
                hist_idx = [clamp(t - (n - 1 - j) * stride) for j in range(n)]
                fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
                images = torch.stack([frames[i] for i in hist_idx])
                future_frames = torch.stack([frames[i] for i in fut_idx])

                act_idxs = [clamp(t + k) for k in range(self.cfg.action_horizon)]
                act_slice = actions_all[act_idxs]
                actions = torch.from_numpy(act_slice.copy())
                action_mask = torch.ones(actions.size(0), dtype=torch.long)
                state_t = torch.from_numpy(states_all[t : t + 1].copy())

                action_text = ""
                if self.action_vocab is not None:
                    steps = self.cfg.action_token_steps or self.cfg.action_horizon
                    tok_bins = self._quantize_actions(act_slice[:steps])
                    action_text = self.action_vocab.text(tok_bins)

                user_body, asst_body = self._build_text(task, images.size(0), action_text)
                input_ids, attention_mask, labels = self._tokenise(user_body, asst_body)
                yield {
                    "images": images,
                    "future_frames": future_frames,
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
        prompt_template=prompt_template,
        llm_backbone=llm_backbone,
    )
    return DataLoader(
        SimulationBCDataset(cfg, tokenizer=tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=eo_collate_fn,
    )
