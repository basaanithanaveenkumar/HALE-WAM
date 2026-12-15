"""Streaming Hugging Face dataset for per-robot pretraining, mid-training and finetuning."""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from loguru import logger
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from Halo_VLA.config.tokens import get_all_custom_tokens, get_token
from Halo_VLA.dataloader.eo_dataset import build_image_transform
from Halo_VLA.exceptions import DatasetNotFoundError

from .hf_streaming_config import HFStreamingConfig


class StreamingRobotDataset(IterableDataset):
    """Streams per-robot episodes directly from Hugging Face Hub without local disk copies.

    Rows arrive ordered by ``(episode_index, frame_index)`` from
    ``datasets.load_dataset(repo_id, split=stage, streaming=True)``. A single-episode buffer
    assembles temporal windows ``(images [n, 3, H, W], future_frames [p, 3, H, W], actions,
    states, tokenized prompt)`` matching :func:`eo_collate_fn`.
    """

    def __init__(self, config: HFStreamingConfig, tokenizer: Any = None) -> None:
        super().__init__()
        self.cfg = config
        self.repo_id = config.resolved_repo_id()
        self.img_transform = build_image_transform(config.img_size, config.img_mean, config.img_std)
        self._token_cache: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._setup_tokenizer(tokenizer)

    def _setup_tokenizer(self, tokenizer: Any) -> None:
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.tokenizer_name, trust_remote_code=True
            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        extra = [t for t in get_all_custom_tokens() if t not in self.tokenizer.get_vocab()]
        if extra:
            self.tokenizer.add_special_tokens({"additional_special_tokens": extra})

        self._image_tok = get_token("image_token")
        self._action_tok = get_token("action_token")
        self._state_tok = get_token("state_token")
        self._world_video_tok = get_token("world_video_token")
        self.pad_token_id = self.tokenizer.pad_token_id or 0
        self.action_vocab = None
        if self.cfg.action_tokens:
            from Halo_VLA.action_tokens.action_token_vocab import ActionTokenVocab

            self.action_vocab = ActionTokenVocab.for_tokenizer(
                self.tokenizer, self.cfg.action_token_bins, register=True
            )

    @staticmethod
    def _rank_and_world() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def __len__(self) -> int:
        total = self.cfg.max_samples or 2000
        return max(1, total // self._rank_and_world()[1])

    def _decode_image(self, raw_bytes: bytes) -> torch.Tensor:
        if not raw_bytes:
            return torch.zeros(3, self.cfg.img_size, self.cfg.img_size)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return self.img_transform(img)

    def _fit_vector(self, vec: list[float] | np.ndarray, target_dim: int) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size == target_dim:
            return arr
        if arr.size > target_dim:
            return arr[:target_dim]
        out = np.zeros(target_dim, dtype=np.float32)
        out[: arr.size] = arr
        return out

    def _build_text(self, task: str, num_images: int, action_text: str = "") -> tuple[str, str]:
        img_tags = " ".join([self._image_tok] * num_images)
        user_body = (
            f"{img_tags} {self._state_tok} Task: {task}\n"
            "Predict the robot motion and describe the next action."
        )
        wv_tokens = self._world_video_tok * self.cfg.num_predict_frames
        assistant_body = f"Executing: {task}\n{wv_tokens}{self._action_tok}{action_text}"
        return user_body, assistant_body

    def _tokenise(self, user_body: str, assistant_body: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from Halo_VLA.config import HaloVLMConfig

        sys_prompt = HaloVLMConfig.system_prompt if hasattr(HaloVLMConfig, "system_prompt") else "You are a helpful robot assistant."
        system_msg = f"{self.cfg.system_prefix}{sys_prompt}{self.cfg.turn_end}"
        human_msg = f"{self.cfg.human_prefix}{user_body}{self.cfg.turn_end}"
        asst_msg = f"{self.cfg.assistant_prefix}{assistant_body}{self.cfg.turn_end}"
        full_text = system_msg + human_msg + asst_msg

        enc = self.tokenizer(
            full_text,
            max_length=self.cfg.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        prompt_text = system_msg + human_msg
        prompt_ids = self.tokenizer(
            prompt_text,
            max_length=self.cfg.max_seq_len,
            truncation=True,
            add_special_tokens=False,
        )["input_ids"]
        n_mask = min(len(prompt_ids), labels.size(0))
        labels[:n_mask] = -100
        labels[attention_mask == 0] = -100
        return input_ids, attention_mask, labels

    def _tokenise_cached(self, user_body: str, assistant_body: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cache tokenized prompts across frames/clips with identical text."""
        key = (user_body, assistant_body)
        cached = self._token_cache.get(key)
        if cached is not None:
            return cached
        value = self._tokenise(user_body, assistant_body)
        if len(self._token_cache) < 2048:
            self._token_cache[key] = value
        return value

    def _episode_windows(self, episode_rows: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        length = len(episode_rows)
        if length == 0:
            return
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)

        if self.cfg.all_moments:
            anchors = list(range(length))
        else:
            first = (n - 1) * stride
            last = length - 1 - p * stride
            anchors = list(range(first, last + 1)) if last >= first else [max(0, min(first, length - 1))]

        def clamp(idx: int) -> int:
            return max(0, min(idx, length - 1))

        needed: set[int] = set()
        for t in anchors:
            for j in range(n):
                needed.add(clamp(t - (n - 1 - j) * stride))
            for j in range(p):
                needed.add(clamp(t + (j + 1) * stride))
        frame_map = {idx: self._decode_image(episode_rows[idx]["image_jpeg"]) for idx in sorted(needed)}

        states = np.stack([self._fit_vector(r["observation_state"], self.cfg.state_dim) for r in episode_rows])
        actions_all = np.stack([self._fit_vector(r["action"], self.cfg.action_dim) for r in episode_rows])

        for t in anchors:
            hist_idx = [clamp(t - (n - 1 - j) * stride) for j in range(n)]
            fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
            images = torch.stack([frame_map[i] for i in hist_idx])
            future_frames = torch.stack([frame_map[i] for i in fut_idx])

            act_slice = actions_all[t : t + self.cfg.action_horizon]
            if len(act_slice) == 0:
                act_slice = np.zeros((1, self.cfg.action_dim), dtype=np.float32)
            actions = torch.from_numpy(act_slice.copy())
            action_mask = torch.ones(actions.size(0), dtype=torch.long)
            state_t = torch.from_numpy(states[t : t + 1].copy())
            state_mask = torch.ones(1, dtype=torch.long)

            action_text = ""
            if self.action_vocab is not None:
                steps = self.cfg.action_token_steps or self.cfg.action_horizon
                tok_rows = []
                for dt in range(steps):
                    row_tok = episode_rows[clamp(t + dt)].get("action_tokens") or []
                    if row_tok:
                        tok_rows.append(np.asarray(row_tok[: self.cfg.action_dim], dtype=np.int64))
                if len(tok_rows) == steps:
                    action_text = self.action_vocab.text(np.stack(tok_rows))

            task = str(episode_rows[t].get("task") or "robot manipulation")
            user_body, asst_body = self._build_text(task, images.size(0), action_text)
            input_ids, attention_mask, labels = self._tokenise_cached(user_body, asst_body)

            yield {
                "images": images,
                "future_frames": future_frames,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": actions,
                "action_mask": action_mask,
                "states": state_t,
                "state_mask": state_mask,
                "num_images": images.size(0),
                "pad_token_id": self.pad_token_id,
            }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        from datasets import load_dataset

        rank, world = self._rank_and_world()
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        part, parts = rank * workers + worker, world * workers

        # The Hub repo ships ``data/{pretrain,midtrain,finetune}-*.parquet``; the default
        # file-name inference collapses all three into one "train" split, so name the
        # shards explicitly and keep the stage as the split name.
        try:
            stream = load_dataset(
                self.repo_id,
                data_files={self.cfg.stage: f"data/{self.cfg.stage}-*.parquet"},
                split=self.cfg.stage,
                streaming=self.cfg.streaming,
            )
        except Exception as exc:
            raise DatasetNotFoundError(
                f"cannot stream {self.repo_id!r} split={self.cfg.stage!r}: {exc}"
            ) from exc

        logger.info(
            "streaming {} [stage={}] (rank {}, worker {}/{})",
            self.repo_id,
            self.cfg.stage,
            rank,
            worker + 1,
            workers,
        )

        shard_filtered = False
        if parts > 1 and getattr(stream, "n_shards", 1) >= parts:
            from datasets.distributed import split_dataset_by_node

            stream = split_dataset_by_node(stream, rank=part, world_size=parts)
            shard_filtered = True

        worker_limit = None
        if self.cfg.max_samples is not None:
            worker_limit = self.cfg.max_samples // parts + (1 if part < (self.cfg.max_samples % parts) else 0)
            if worker_limit == 0:
                return

        yielded = 0
        current_ep: int | None = None
        ep_ordinal = 0
        ep_rows: list[dict[str, Any]] = []

        for row in stream:
            ep_idx = int(row["episode_index"])
            if current_ep is None:
                current_ep = ep_idx
            if ep_idx != current_ep:
                if shard_filtered or ep_ordinal % parts == part:
                    for sample in self._episode_windows(ep_rows):
                        if worker_limit is not None and yielded >= worker_limit:
                            return
                        yield sample
                        yielded += 1
                ep_rows = []
                ep_ordinal += 1
                current_ep = ep_idx
            if shard_filtered or ep_ordinal % parts == part:
                ep_rows.append(row)

        if ep_rows and (shard_filtered or ep_ordinal % parts == part):
            for sample in self._episode_windows(ep_rows):
                if worker_limit is not None and yielded >= worker_limit:
                    return
                yield sample
                yielded += 1
