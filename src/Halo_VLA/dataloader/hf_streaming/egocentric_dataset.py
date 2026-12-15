"""Streaming human egocentric hand video dataset (EgoDex via Hugging Face Hub)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.exceptions import DatasetNotFoundError

from .hf_streaming_config import HFStreamingConfig
from .hf_streaming_dataset import StreamingRobotDataset


class StreamingEgocentricDataset(StreamingRobotDataset):
    """Streams human egocentric manipulation videos (default: ``jesbu1/egodex_rfm``).

    Downloads and decodes each short MP4 clip on the fly into temporal past/future
    frame windows with task prompts for world-model & vision-language pretraining.
    Since human videos do not carry robot joint commands, ``action_mask`` is zeroed.
    """

    def __init__(
        self,
        config: HFStreamingConfig,
        tokenizer: Any = None,
        egocentric_config: str = "egodex_test",
    ) -> None:
        super().__init__(config, tokenizer=tokenizer)
        self.repo_id = config.repo_id or "jesbu1/egodex_rfm"
        self.egocentric_config = egocentric_config

    def _decode_video_frames(self, rel_path: str, max_frames: int = 48) -> list[torch.Tensor]:
        import av
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(self.repo_id, rel_path, repo_type="dataset")
        raw_arrays: list[np.ndarray] = []
        with av.open(local) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx >= max_frames:
                    break
                raw_arrays.append(frame.to_ndarray(format="rgb24"))
        if not raw_arrays:
            return []
        stacked = torch.from_numpy(np.stack(raw_arrays)).permute(0, 3, 1, 2).float() / 255.0
        if stacked.shape[-2:] != (self.cfg.img_size, self.cfg.img_size):
            stacked = F.interpolate(
                stacked, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False
            )
        mean = torch.tensor(self.cfg.img_mean, dtype=stacked.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.cfg.img_std, dtype=stacked.dtype).view(1, 3, 1, 1)
        stacked = (stacked - mean) / std
        return list(stacked.unbind(0))

    def _clip_windows(self, frames: list[torch.Tensor], task: str) -> Iterator[dict[str, Any]]:
        length = len(frames)
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        if length < 2:
            return
        anchors = [0] if not self.cfg.all_moments else list(range(0, max(1, length - p * stride), max(1, stride)))

        def clamp(idx: int) -> int:
            return max(0, min(idx, length - 1))

        zeros_state = torch.zeros(1, self.cfg.state_dim, dtype=torch.float32)
        zeros_act = torch.zeros(self.cfg.action_horizon, self.cfg.action_dim, dtype=torch.float32)
        zero_act_mask = torch.zeros(self.cfg.action_horizon, dtype=torch.long)

        for t in anchors:
            hist_idx = [clamp(t - (n - 1 - j) * stride) for j in range(n)]
            fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
            images = torch.stack([frames[i] for i in hist_idx])
            future_frames = torch.stack([frames[i] for i in fut_idx])

            img_tags = " ".join([self._image_tok] * images.size(0))
            wv_tokens = self._world_video_tok * p
            user_body = (
                f"{img_tags} {self._state_tok} Human egocentric hand demonstration: {task}\n"
                "Observe the human hand manipulation and predict the upcoming visual transition."
            )
            asst_body = f"Hand motion: {task}\n{wv_tokens}"
            input_ids, attention_mask, labels = self._tokenise_cached(user_body, asst_body)
            yield {
                "images": images,
                "future_frames": future_frames,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": zeros_act,
                "action_mask": zero_act_mask,
                "states": zeros_state,
                "state_mask": torch.zeros(1, dtype=torch.long),
                "num_images": images.size(0),
                "pad_token_id": self.pad_token_id,
            }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        from datasets import load_dataset
        from torch.utils.data import get_worker_info

        rank, world = self._rank_and_world()
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        part, parts = rank * workers + worker, world * workers

        try:
            stream = load_dataset(
                self.repo_id,
                self.egocentric_config,
                split="train",
                streaming=True,
            )
        except Exception as exc:
            raise DatasetNotFoundError(
                f"cannot stream egocentric dataset {self.repo_id!r} ({self.egocentric_config}): {exc}"
            ) from exc

        logger.info(
            "streaming egocentric human video {} [config={}] (rank {}, worker {}/{})",
            self.repo_id,
            self.egocentric_config,
            rank,
            worker + 1,
            workers,
        )
        worker_limit = None
        if self.cfg.max_samples is not None:
            worker_limit = self.cfg.max_samples // parts + (1 if part < (self.cfg.max_samples % parts) else 0)
            if worker_limit == 0:
                return

        yielded = 0
        clip_ordinal = 0

        for row in stream:
            if row.get("is_robot") is True:
                continue
            rel_path = row.get("frames")
            if not rel_path:
                continue
            is_mine = clip_ordinal % parts == part
            clip_ordinal += 1
            if not is_mine:
                continue
            try:
                frames = self._decode_video_frames(str(rel_path))
            except Exception as exc:
                logger.warning("skipping unreadable clip {}: {}", rel_path, exc)
                continue
            task = str(row.get("task") or "human hand manipulation")
            for sample in self._clip_windows(frames, task):
                if worker_limit is not None and yielded >= worker_limit:
                    return
                yield sample
                yielded += 1
