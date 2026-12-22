"""Streaming dataset adapter for ``RoboCOIN/Airbot_MMK2_stack_cup`` (Apache-2.0, LeRobot v2.1)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader

from Halo_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Halo_VLA.data.datasets.eo_dataset import eo_collate_fn
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig
from Halo_VLA.data.datasets.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
from Halo_VLA.data.datasets.horizon_sampler import HorizonWindowSampler


class AirbotMMK2Dataset(StreamingRobotDataset):
    """Streams ``RoboCOIN/Airbot_MMK2_stack_cup`` episodes with 36-DoF actions and subtask language.

    Uses ``observation.images.cam_head_rgb`` as the primary world-model camera so future-frame
    geometry matches the single-camera pretraining stage, while supporting all 4 RGB cameras as
    VLM inputs. Emits ``action_dim_mask`` (all ones for 36-DoF) plus ``dino_key`` and ``depth_key``
    for offline DINOv2 and DA3-SMALL precomputation.
    """

    DEFAULT_REPO_ID = "RoboCOIN/Airbot_MMK2_stack_cup"
    PRIMARY_CAMERA = "observation.images.cam_head_rgb"
    NATIVE_ACTION_DIM = 36

    def __init__(
        self,
        config: HFStreamingConfig,
        tokenizer: Any = None,
        repo_id: str = DEFAULT_REPO_ID,
    ) -> None:
        super().__init__(config, tokenizer=tokenizer)
        self.repo_id = repo_id
        self._tasks: dict[int, str] = {}
        self._subtasks: dict[int, str] = {}
        self._estimated_full_len: int | None = None

    def __len__(self) -> int:
        if self.cfg.max_samples is not None:
            return max(1, int(self.cfg.max_samples) // self._rank_and_world()[1])
        if self._estimated_full_len is None:
            est = 2000
            try:
                from huggingface_hub import hf_hub_download

                info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
                info = json.loads(Path(info_path).read_text())
                total_frames = int(info.get("total_frames", 2000))
                est = max(1, math.ceil(total_frames / max(1, int(self.cfg.frame_stride))))
            except Exception as exc:
                logger.debug("AirbotMMK2Dataset __len__ fallback ({})", exc)
            self._estimated_full_len = est
        return max(1, self._estimated_full_len // self._rank_and_world()[1])

    def _load_metadata(self) -> None:
        if self._tasks:
            return
        from huggingface_hub import hf_hub_download

        try:
            tasks_path = hf_hub_download(self.repo_id, "meta/tasks.jsonl", repo_type="dataset")
            for line in Path(tasks_path).read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._tasks[int(row["task_index"])] = str(row["task"])
        except Exception as exc:
            logger.warning("AirbotMMK2 tasks.jsonl load skipped: {}", exc)

        try:
            sub_path = hf_hub_download(self.repo_id, "annotations/subtask_annotations.jsonl", repo_type="dataset")
            for line in Path(sub_path).read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._subtasks[int(row["subtask_index"])] = str(row["subtask"])
        except Exception as exc:
            logger.warning("AirbotMMK2 subtask_annotations.jsonl load skipped: {}", exc)

    def _decode_video_frames(self, video_path: Path) -> list[np.ndarray]:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        frames: list[np.ndarray] = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        return frames

    def _resolve_instruction(self, row: dict[str, Any]) -> str:
        task_idx = int(row.get("task_index", 0))
        task_txt = self._tasks.get(task_idx, "pick up the cup by hand and stack it on top of another cup.")
        sub_ann = row.get("subtask_annotation")
        if sub_ann is not None:
            for idx in (sub_ann if isinstance(sub_ann, (list, tuple, np.ndarray)) else [sub_ann]):
                label = self._subtasks.get(int(idx), "")
                if label and label.lower() not in ("null", "end"):
                    return f"{task_txt} Current subtask: {label}."
        return task_txt

    def _action_dim_mask(self) -> torch.Tensor:
        return EmbodimentSlots.mask("airbot_mmk2", self.cfg.action_dim)

    def _iter_raw_windows(
        self,
    ) -> Iterator[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]]:
        """Yield ``(key, hist_images, fut_frames, state_t, actions_t, action_mask_t, instruction)``."""
        import pandas as pd
        from huggingface_hub import hf_hub_download

        self._load_metadata()
        info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
        info = json.loads(Path(info_path).read_text())
        total_eps = int(info.get("total_episodes", 0))
        if getattr(self.cfg, "max_episodes", None) is not None:
            total_eps = min(total_eps, max(1, int(self.cfg.max_episodes)))
        n = self.cfg.num_sample_frames
        p = self.cfg.num_predict_frames
        stride = max(1, self.cfg.frame_stride)
        limit = self.cfg.max_samples
        ep_fps = float(info.get("fps", 30) or 30)
        pred_h = getattr(self.cfg, "prediction_horizon_seconds", None)
        hist_h = getattr(self.cfg, "history_horizon_seconds", None)
        sampler = (
            HorizonWindowSampler(
                fps=ep_fps,
                prediction_horizon_seconds=float(pred_h),
                history_horizon_seconds=float(hist_h) if (hist_h is not None and float(hist_h) > 0) else None,
                stride_horizon_seconds=getattr(self.cfg, "stride_horizon_seconds", None),
                num_sample_frames=n,
                num_predict_frames=p,
                action_horizon=self.cfg.action_horizon,
                fallback_frame_stride=stride,
            )
            if pred_h is not None and float(pred_h) > 0
            else None
        )
        multi_state = bool(hist_h is not None and float(hist_h) > 0)
        yielded = 0
        dim_mask = self._action_dim_mask()
        del dim_mask

        for ep_idx in range(total_eps):
            if limit is not None and yielded >= limit:
                return
            ep_split = getattr(self, "episode_split", None)
            if ep_split is not None and not ep_split.includes(f"airbot:{ep_idx}"):
                continue
            chunk = ep_idx // int(info.get("chunks_size", 1000))
            pq_rel = f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
            vid_rel = f"videos/chunk-{chunk:03d}/{self.PRIMARY_CAMERA}/episode_{ep_idx:06d}.mp4"
            pq_path = Path(hf_hub_download(self.repo_id, pq_rel, repo_type="dataset"))
            vid_path = Path(hf_hub_download(self.repo_id, vid_rel, repo_type="dataset"))
            df = pd.read_parquet(pq_path)
            rgb_frames = self._decode_video_frames(vid_path)
            length = min(len(df), len(rgb_frames))
            if length <= 1:
                continue

            states_arr = np.stack([EmbodimentSlots.pack(np.asarray(x, dtype=np.float32), "airbot_mmk2", self.cfg.state_dim) for x in df["observation.state"].iloc[:length]], axis=0)
            actions_arr = np.stack([EmbodimentSlots.pack(np.asarray(x, dtype=np.float32), "airbot_mmk2", self.cfg.action_dim) for x in df["action"].iloc[:length]], axis=0)
            tensors = [self.img_transform(Image.fromarray(img)) for img in rgb_frames[:length]]

            anchors = sampler.anchors(length, require_full_horizon=False) if sampler is not None else list(range(0, length, stride))
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
                if sampler is not None:
                    hist_idx = sampler.history_indices(t, length)
                    fut_idx = sampler.future_indices(t, length)
                    act_interp, act_valid = sampler.interpolate_actions(actions_arr, t)
                    act_t = torch.from_numpy(act_interp)
                    act_mask_t = torch.from_numpy(act_valid).long()
                else:
                    hist_idx = [max(0, min(t - (n - 1 - j) * stride, length - 1)) for j in range(n)]
                    fut_idx = [max(0, min(t + (j + 1) * stride, length - 1)) for j in range(p)]
                    act_idxs = [max(0, min(t + k, length - 1)) for k in range(self.cfg.action_horizon)]
                    act_t = torch.from_numpy(actions_arr[act_idxs].copy())
                    act_mask_t = torch.tensor(
                        [1 if (t + k) < length else 0 for k in range(self.cfg.action_horizon)],
                        dtype=torch.long,
                    )
                hist_imgs = torch.stack([tensors[i] for i in hist_idx], dim=0)
                fut_imgs = torch.stack([tensors[i] for i in fut_idx], dim=0)
                state_t = torch.from_numpy(states_arr[hist_idx if multi_state else [hist_idx[-1]]].copy())
                row = df.iloc[t].to_dict()
                instruction = self._resolve_instruction(row)
                key = f"airbot_mmk2|{ep_idx}|{t}|{p}|{self.cfg.img_size}"
                yield key, hist_imgs, fut_imgs, state_t, act_t, act_mask_t, instruction
                yielded += 1

    def sample_episode(self, max_frames: int = 120, episode_index: int = 0) -> dict[str, Any] | None:
        """Return raw uint8 RGB frames, states, actions, and instruction for one real episode."""
        import pandas as pd
        from huggingface_hub import hf_hub_download

        self._load_metadata()
        info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
        info = json.loads(Path(info_path).read_text())
        total_eps = int(info.get("total_episodes", 0))
        if total_eps == 0:
            return None
        ep_idx = max(0, min(int(episode_index), total_eps - 1))
        chunk = ep_idx // int(info.get("chunks_size", 1000))
        pq_path = Path(hf_hub_download(self.repo_id, f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet", repo_type="dataset"))
        vid_path = Path(hf_hub_download(self.repo_id, f"videos/chunk-{chunk:03d}/{self.PRIMARY_CAMERA}/episode_{ep_idx:06d}.mp4", repo_type="dataset"))
        df = pd.read_parquet(pq_path)
        rgb_frames = self._decode_video_frames(vid_path)
        length = min(len(df), len(rgb_frames))
        if length == 0:
            return None
        end = min(length, max(1, int(max_frames)))
        states_arr = np.stack(
            [EmbodimentSlots.pack(np.asarray(x, dtype=np.float32), "airbot_mmk2", self.cfg.state_dim) for x in df["observation.state"].iloc[:end]],
            axis=0,
        )
        actions_arr = np.stack(
            [EmbodimentSlots.pack(np.asarray(x, dtype=np.float32), "airbot_mmk2", self.cfg.action_dim) for x in df["action"].iloc[:end]],
            axis=0,
        )
        instruction = self._resolve_instruction(df.iloc[0].to_dict())
        return {
            "frames": rgb_frames[:end],
            "states": states_arr,
            "actions": actions_arr,
            "action_dim_mask": EmbodimentSlots.mask("airbot_mmk2", self.cfg.action_dim).numpy(),
            "instruction": instruction,
            "task": "airbot_mmk2_stack_cup",
            "dataset_label": self.repo_id,
            "fps": int(info.get("fps", 15)),
        }

    def iter_dino_future_frames(self) -> Iterator[tuple[str, torch.Tensor]]:
        for key, _, fut_imgs, _, _, _, _ in self._iter_raw_windows():
            yield key, fut_imgs

    def iter_depth_frames(self) -> Iterator[tuple[str, torch.Tensor, torch.Tensor]]:
        for key, hist_imgs, fut_imgs, _, _, _, _ in self._iter_raw_windows():
            yield key, hist_imgs[-1], fut_imgs

    def __iter__(self) -> Iterator[dict[str, Any]]:
        logger.info("streaming {} (max_samples={})", self.repo_id, self.cfg.max_samples)
        dim_mask = self._action_dim_mask()
        for key, hist_imgs, fut_imgs, state_t, act_t, act_mask_t, instruction in self._iter_raw_windows():
            img_tags = self.prompt_template.format_camera_tokens(
                ("head_cam",), hist_imgs.size(0), self._image_tok
            )
            state_tags = " ".join([self._state_tok] * state_t.size(0))
            user_body = (
                f"{img_tags} {state_tags} Task: {instruction}\n"
                "Predict the future depth, metric scene rollout, and next action."
            )
            wv_tokens = self._world_video_tok * self.cfg.num_predict_frames
            asst_body = f"{wv_tokens}{self._action_tok}"
            input_ids, attention_mask, labels = self._tokenise(user_body, asst_body)
            yield {
                "images": hist_imgs,
                "future_frames": fut_imgs,
                "dino_key": key,
                "depth_key": key,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": act_t,
                "action_mask": act_mask_t,
                "action_dim_mask": dim_mask.clone(),
                "states": state_t,
                "state_mask": torch.ones(state_t.size(0), dtype=torch.long),
                "num_images": hist_imgs.size(0),
                "pad_token_id": self.pad_token_id,
            }


def build_airbot_mmk2_dataloader(
    *,
    repo_id: str = AirbotMMK2Dataset.DEFAULT_REPO_ID,
    batch_size: int = 2,
    tokenizer: Any = None,
    img_size: int = 224,
    max_seq_len: int = 512,
    action_dim: int = 36,
    state_dim: int = 36,
    num_sample_frames: int = 3,
    num_predict_frames: int = 6,
    frame_stride: int = 5,
    prediction_horizon_seconds: float | None = None,
    history_horizon_seconds: float | None = None,
    stride_horizon_seconds: float | None = None,
    action_horizon: int = 16,
    max_samples: int | None = 4000,
    max_episodes: int | None = None,
    prompt_template: str = "auto",
    system_prompt: str | None = None,
    llm_backbone: str | None = None,
) -> DataLoader:
    """Build a streaming ``DataLoader`` for ``RoboCOIN/Airbot_MMK2_stack_cup``."""
    cfg = HFStreamingConfig(
        img_size=img_size,
        max_seq_len=max_seq_len,
        action_dim=action_dim,
        state_dim=state_dim,
        num_sample_frames=num_sample_frames,
        num_predict_frames=num_predict_frames,
        frame_stride=frame_stride,
        prediction_horizon_seconds=prediction_horizon_seconds,
        history_horizon_seconds=history_horizon_seconds,
        stride_horizon_seconds=stride_horizon_seconds,
        action_horizon=action_horizon,
        max_samples=max_samples,
        max_episodes=max_episodes,
        prompt_template=prompt_template,
        system_prompt=system_prompt,
        llm_backbone=llm_backbone,
    )
    return DataLoader(
        AirbotMMK2Dataset(cfg, tokenizer=tokenizer, repo_id=repo_id),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=eo_collate_fn,
    )
