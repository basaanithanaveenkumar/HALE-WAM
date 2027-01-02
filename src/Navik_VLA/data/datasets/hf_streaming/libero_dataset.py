"""Streaming Hugging Face dataset for all LIBERO benchmark suites."""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from torch.utils.data import get_worker_info

from Navik_VLA.core.exceptions import DatasetNotFoundError

from .hf_streaming_config import LIBERO_SUITE_REPOS, HFStreamingConfig
from .hf_streaming_dataset import StreamingRobotDataset

PRIMARY_IMAGE_KEYS = ("observation.images.image", "image", "image_jpeg", "observation.images.front")
WRIST_IMAGE_KEYS = ("observation.images.wrist_image", "observation.images.image2", "wrist_image")
STATE_KEYS = ("observation.state", "state", "observation_state")
ACTION_KEYS = ("action", "actions")


class StreamingLiberoDataset(StreamingRobotDataset):
    """Streams any LeRobot/LIBERO Hugging Face suite cleanly into HALE-WAM windows.

    Supports all suites via ``libero_suite`` (``all`` -> ``HuggingFaceVLA/libero`` covering
    LIBERO-Spatial/Object/Goal/10; ``spatial``, ``object``, ``goal``, ``10`` ->
    ``lerobot/libero_*_image``; ``pi`` -> ``physical-intelligence/libero``; or any custom
    ``repo_id``). Resolves ``task_index`` prompts from ``meta/tasks.parquet`` or
    ``meta/tasks.jsonl``, shards episodes across workers *before* decoding images, and
    batches image resize + normalization on tensors for higher throughput.
    """

    def __init__(self, config: HFStreamingConfig, tokenizer: Any = None) -> None:
        super().__init__(config, tokenizer=tokenizer)
        if not config.repo_id:
            self.repo_id = LIBERO_SUITE_REPOS.get(config.libero_suite, "HuggingFaceVLA/libero")
        self._task_lookup: dict[int, str] | None = None

    def _load_task_lookup(self) -> dict[int, str]:
        """Resolve ``task_index -> natural language instruction`` from Hub metadata."""
        if self._task_lookup is not None:
            return self._task_lookup
        lookup: dict[int, str] = {}
        try:
            import json

            from huggingface_hub import HfApi, hf_hub_download

            files = set(HfApi().list_repo_files(self.repo_id, repo_type="dataset"))
            if "meta/tasks.parquet" in files:
                import pyarrow.parquet as pq

                tbl = pq.read_table(hf_hub_download(self.repo_id, "meta/tasks.parquet", repo_type="dataset"))
                for row in tbl.to_pylist():
                    idx = row.get("task_index")
                    text = row.get("task") or row.get("__index_level_0__")
                    if idx is not None and text:
                        lookup[int(idx)] = str(text)
            elif "meta/tasks.jsonl" in files:
                path = hf_hub_download(self.repo_id, "meta/tasks.jsonl", repo_type="dataset")
                with open(path) as handle:
                    for line in handle:
                        rec = json.loads(line)
                        if "task_index" in rec and "task" in rec:
                            lookup[int(rec["task_index"])] = str(rec["task"])
        except Exception as exc:
            logger.debug("could not load task metadata for {}: {}", self.repo_id, exc)
        self._task_lookup = lookup
        return lookup

    @staticmethod
    def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
        for key in keys:
            if key in row and row[key] is not None:
                return row[key]
        return None

    @staticmethod
    def _to_rgb_array(raw: Any) -> np.ndarray | None:
        if raw is None:
            return None
        if isinstance(raw, Image.Image):
            return np.asarray(raw.convert("RGB"), dtype=np.uint8)
        if isinstance(raw, dict) and raw.get("bytes"):
            return np.asarray(Image.open(io.BytesIO(raw["bytes"])).convert("RGB"), dtype=np.uint8)
        if isinstance(raw, (bytes, bytearray)):
            return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
        if isinstance(raw, np.ndarray):
            return raw[..., :3].astype(np.uint8, copy=False)
        return None

    def _batch_transform_frames(self, arrays: list[np.ndarray | None]) -> list[torch.Tensor]:
        """Vectorized batch resize + ImageNet normalization across selected frames."""
        valid_idx = [i for i, a in enumerate(arrays) if a is not None]
        out = [torch.zeros(3, self.cfg.img_size, self.cfg.img_size) for _ in arrays]
        if not valid_idx:
            return out
        stacked = torch.from_numpy(np.stack([arrays[i] for i in valid_idx])).permute(0, 3, 1, 2).float() / 255.0
        if stacked.shape[-2:] != (self.cfg.img_size, self.cfg.img_size):
            stacked = F.interpolate(
                stacked, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False
            )
        mean = torch.tensor(self.cfg.img_mean, dtype=stacked.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.cfg.img_std, dtype=stacked.dtype).view(1, 3, 1, 1)
        stacked = (stacked - mean) / std
        for pos, orig_i in enumerate(valid_idx):
            out[orig_i] = stacked[pos]
        return out

    def _row_task_text(self, row: dict[str, Any], task_lookup: dict[int, str]) -> str:
        if row.get("task"):
            return str(row["task"])
        idx = row.get("task_index")
        if idx is not None and int(idx) in task_lookup:
            return task_lookup[int(idx)]
        return "LIBERO tabletop manipulation"

    def _episode_windows(self, episode_rows: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        length = len(episode_rows)
        if length == 0:
            return
        task_lookup = self._load_task_lookup()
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

        sorted_needed = sorted(needed)
        raw_primary = [self._to_rgb_array(self._first_present(episode_rows[i], PRIMARY_IMAGE_KEYS)) for i in sorted_needed]
        tensors_primary = self._batch_transform_frames(raw_primary)
        frame_map = {idx: tensor for idx, tensor in zip(sorted_needed, tensors_primary)}

        wrist_map: dict[int, torch.Tensor] = {}
        if self.cfg.include_wrist_camera and any(
            self._first_present(episode_rows[i], WRIST_IMAGE_KEYS) is not None for i in sorted_needed[:1]
        ):
            raw_wrist = [self._to_rgb_array(self._first_present(episode_rows[i], WRIST_IMAGE_KEYS)) for i in sorted_needed]
            tensors_wrist = self._batch_transform_frames(raw_wrist)
            wrist_map = {idx: tensor for idx, tensor in zip(sorted_needed, tensors_wrist)}

        states = np.stack(
            [self._fit_vector(self._first_present(r, STATE_KEYS) or 0.0, self.cfg.state_dim) for r in episode_rows]
        )
        actions_all = np.stack(
            [self._fit_vector(self._first_present(r, ACTION_KEYS) or 0.0, self.cfg.action_dim) for r in episode_rows]
        )

        for t in anchors:
            hist_idx = [clamp(t - (n - 1 - j) * stride) for j in range(n)]
            fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
            hist_frames = [frame_map[i] for i in hist_idx]
            if wrist_map and t in wrist_map:
                hist_frames.append(wrist_map[t])
            images = torch.stack(hist_frames)
            future_frames = torch.stack([frame_map[i] for i in fut_idx])

            act_slice = actions_all[t : t + self.cfg.action_horizon]
            if len(act_slice) == 0:
                act_slice = np.zeros((1, self.cfg.action_dim), dtype=np.float32)
            actions = torch.from_numpy(act_slice.copy())
            action_mask = torch.ones(actions.size(0), dtype=torch.long)
            state_t = torch.from_numpy(states[t : t + 1].copy())
            state_mask = torch.ones(1, dtype=torch.long)

            task = self._row_task_text(episode_rows[t], task_lookup)
            user_body, asst_body = self._build_text(task, images.size(0), "")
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

        try:
            stream = load_dataset(
                self.repo_id,
                split="train",
                streaming=self.cfg.streaming,
            )
        except Exception as exc:
            raise DatasetNotFoundError(f"cannot stream LIBERO dataset {self.repo_id!r}: {exc}") from exc

        logger.info(
            "streaming LIBERO {} [suite={}] (rank {}, worker {}/{})",
            self.repo_id,
            self.cfg.libero_suite,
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
            ep_idx = int(row.get("episode_index", 0))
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
