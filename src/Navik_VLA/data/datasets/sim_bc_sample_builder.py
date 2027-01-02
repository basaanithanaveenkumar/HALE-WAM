"""Sample tensor, action, prompt, and preview builder for simulation BC datasets."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler
from Navik_VLA.data.datasets.sim_bc_geometry_packer import SimBCGeometryPacker
from Navik_VLA.data.datasets.sim_camera_track import SimCameraTrack
from Navik_VLA.data.datasets.sim_episode import SimEpisode
from Navik_VLA.data.generation.geometry_encoding import depth_to_display, encode_depth
from Navik_VLA.simulation.tasks.sim_task_spec import SimTaskSpec


class SimBCSampleBuilder:
    """Packs windowed simulation episodes into training dicts and preview payloads."""

    def __init__(
        self,
        cfg: HFStreamingConfig,
        cameras: tuple[str, ...],
        *,
        embodiment: str = "simulation_bc",
    ) -> None:
        self.cfg = cfg
        self.cameras = cameras
        self.embodiment = embodiment

    def quantize_actions(self, act_seq: np.ndarray) -> np.ndarray:
        """Quantize normalized ``[-1, 1]`` actions into discrete token bin indices."""
        scaled = np.clip((act_seq + 1.0) * 0.5, 0.0, 1.0)
        bins = self.cfg.action_token_bins - 1
        return np.clip(np.round(scaled * bins), 0, bins).astype(np.int64)

    def build_phase_text(
        self,
        prompt_template: Any,
        image_tok: str,
        state_tok: str,
        world_video_tok: str,
        action_tok: str,
        task: str,
        phase: str,
        num_images: int,
        action_text: str = "",
        num_states: int = 1,
    ) -> tuple[str, str]:
        """Format user and assistant prompt bodies with camera, state, world, and action tokens."""
        per_cam = max(1, num_images // max(1, len(self.cameras)))
        img_tags = prompt_template.format_camera_tokens(self.cameras, per_cam, image_tok)
        state_tags = " ".join([state_tok] * max(1, num_states))
        user_body = (
            f"{img_tags} {state_tags} Task: {task}\n"
            "Predict the future geometry, camera motion, visual rollout, and next action."
        )
        wv_per_frame = max(1, int(getattr(self.cfg, "num_world_tokens_per_frame", 1)))
        n_act_q = max(1, int(getattr(self.cfg, "num_action_query_tokens", 1)))
        wv_tokens = world_video_tok * (self.cfg.num_predict_frames * wv_per_frame)
        act_tokens = action_tok * n_act_q
        assistant_body = f"Step plan: {phase}\n{wv_tokens}{act_tokens}{action_text}"
        return user_body, assistant_body

    def build_sample(
        self,
        *,
        ep: SimEpisode,
        pred_tracks: list[SimCameraTrack],
        flow_caches: list[dict[tuple[int, int], np.ndarray]],
        t: int,
        hist_idx: list[int],
        fut_idx_cam: list[int],
        sampler: HorizonWindowSampler | None,
        multi_state: bool,
        task: str,
        compute_gt_chunk: Callable[..., tuple[np.ndarray, np.ndarray]],
        action_vocab: Any,
        format_prompt: Callable[..., tuple[str, str]],
        tokenise: Callable[[str, str], tuple[Any, Any, Any]],
        pad_token_id: int,
    ) -> dict[str, Any]:
        """Build one windowed training dict from an episode anchor ``t``."""
        length = len(pred_tracks[0].frames)
        images = torch.stack([tr.frames[i] for tr in ep.tracks for i in hist_idx])
        future_frames = torch.stack([tr.frames[i] for tr in pred_tracks for i in fut_idx_cam])
        packed = SimBCGeometryPacker.pack(
            all_tracks=ep.tracks,
            pred_tracks=pred_tracks,
            flow_caches=flow_caches,
            anchor=t,
            fut_idx_cam=fut_idx_cam,
        )
        moments = [t, *fut_idx_cam]
        q_moments = ep.qpos_14[moments]
        ctrl_moments = ep.ctrl_14[moments]
        offsets_fut = (ctrl_moments[1:] - q_moments[1:]) - (ctrl_moments[0:1] - q_moments[0:1])

        if sampler is not None:
            dt_steps = sampler.pred_frames / max(1, self.cfg.action_horizon)
            act_slice, act_valid_arr = compute_gt_chunk(
                ep.ctrl_14,
                ep.action_scale,
                t,
                dt_steps,
                self.cfg.action_horizon,
                self.cfg.action_dim,
                embodiment=self.embodiment,
            )
            actions, action_mask = torch.from_numpy(act_slice), torch.from_numpy(act_valid_arr).long()
        else:
            act_idxs = [max(0, min(t + k, length - 1)) for k in range(self.cfg.action_horizon)]
            act_slice = ep.actions[act_idxs]
            actions = torch.from_numpy(act_slice.copy())
            action_mask = torch.tensor(
                [1 if t + k < length else 0 for k in range(self.cfg.action_horizon)], dtype=torch.long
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
        if action_vocab is not None:
            steps = self.cfg.action_token_steps or self.cfg.action_horizon
            action_text = action_vocab.text(self.quantize_actions(act_slice[:steps]))

        user_body, asst_body = format_prompt(
            task, ep.phase_texts[t], images.size(0), action_text, num_states=num_states
        )
        input_ids, attention_mask, labels = tokenise(user_body, asst_body)
        camera: dict[str, torch.Tensor] = {}
        if all(tr.calibration is not None for tr in ep.tracks):
            camera = {
                "intrinsics": torch.cat(
                    [tr.calibration.intrinsics.expand(len(hist_idx), 3, 3) for tr in ep.tracks], dim=0
                ).clone(),
                "cam_to_ego": torch.cat([tr.calibration.cam_to_ego[hist_idx] for tr in ep.tracks], dim=0),
            }
        return {
            **camera,
            "images": images,
            "future_frames": future_frames,
            **{k: torch.from_numpy(v) for k, v in packed.items()},
            "joint_states": torch.from_numpy(q_moments),
            "joint_offsets": torch.from_numpy(offsets_fut.astype(np.float32)),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "actions": actions,
            "action_mask": action_mask,
            "action_dim_mask": EmbodimentSlots.mask(self.embodiment, self.cfg.action_dim),
            "states": state_t,
            "state_mask": state_mask,
            "num_images": images.size(0),
            "pad_token_id": pad_token_id,
        }

    def build_episode_summary(
        self,
        ep: SimEpisode,
        primary: SimCameraTrack,
        end: int,
        task_spec: SimTaskSpec | None,
        default_task: str,
        task_kind: str,
    ) -> dict[str, Any]:
        """Convert one cached episode into display-ready RGB/depth frames and metadata."""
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
        return {
            "frames": rgb_frames,
            "depth_frames": depth_frames,
            "states": ep.states[:end].copy(),
            "actions": ep.actions[:end].copy(),
            "ctrl_14": ep.ctrl_14[:end].copy(),
            "action_scale": (
                ep.action_scale.copy() if ep.action_scale is not None else np.ones(14, dtype=np.float32)
            ),
            "action_dim_mask": EmbodimentSlots.mask(self.embodiment, self.cfg.action_dim).numpy(),
            "instruction": task_spec.instruction if task_spec is not None else default_task,
            "task": task_kind,
            "dataset_label": f"simulation_bc ({task_kind})",
            "fps": max(1, int(round(1.0 / max(1e-6, float(ep.policy_dt))))),
        }
