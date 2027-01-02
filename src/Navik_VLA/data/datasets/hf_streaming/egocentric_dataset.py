"""Streaming human egocentric hand manipulation datasets (action-labeled LeRobot v3.0 & EgoDex)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError
from Navik_VLA.data.datasets.hf_streaming.egocentric_media_mixin import EgocentricMediaMixin
from Navik_VLA.data.datasets.hf_streaming.egocentric_metadata_mixin import (
    DEFAULT_EGOCENTRIC_REPO,
    EgocentricMetadataMixin,
    gated_repo_message,
)
from Navik_VLA.data.datasets.hf_streaming.egocentric_window_mixin import EgocentricWindowMixin

from .hf_streaming_config import HFStreamingConfig
from .hf_streaming_dataset import StreamingRobotDataset

_gated_repo_message = gated_repo_message

__all__ = ["DEFAULT_EGOCENTRIC_REPO", "StreamingEgocentricDataset"]


class StreamingEgocentricDataset(
    EgocentricMetadataMixin,
    EgocentricMediaMixin,
    EgocentricWindowMixin,
    StreamingRobotDataset,
):
    """Streams human egocentric manipulation videos & hand actions from Hugging Face Hub.

    Supports LeRobot v3.0 action-labeled egocentric datasets (default:
    ``arete-robotics/egocentric-10k-actions-sample``) and legacy clip-only video datasets.
    """

    def __init__(
        self,
        config: HFStreamingConfig,
        tokenizer: Any = None,
        egocentric_config: str = "default",
        run_geocalib_in_workers: bool = True,
    ) -> None:
        super().__init__(config, tokenizer=tokenizer)
        self.repo_id = config.repo_id or DEFAULT_EGOCENTRIC_REPO
        self.egocentric_config = egocentric_config
        self.run_geocalib_in_workers = run_geocalib_in_workers
        self._geocalib = None
        self._session_calibrations: dict[tuple, Any] = {}
        self._fps: float | None = None
        self._video_hw: tuple[int, int] = (360, 640)
        self._video_hw_from_meta: bool = False
        self._has_intrinsics_column: bool | None = None
        self._timing_logged: bool = False
        self._captions: dict[int, str] = {}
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
                fps = max(1, int(info.get("fps", 15)))
                stride_s = getattr(self.cfg, "stride_horizon_seconds", None)
                pred_s = getattr(self.cfg, "prediction_horizon_seconds", None)
                stride_frames = max(1, int(round(float(stride_s) * fps))) if stride_s else max(1, int(self.cfg.frame_stride))
                pred_frames = int(round(float(pred_s) * fps)) if pred_s else 0
                usable = max(1, int(info.get("total_frames", 2000)) - int(info.get("total_episodes", 0)) * pred_frames)
                est = max(1, usable // stride_frames)
            except Exception as exc:
                logger.debug("StreamingEgocentricDataset __len__ fallback ({})", exc)
            self._estimated_full_len = est
        return max(1, self._estimated_full_len // self._rank_and_world()[1])

    def _iter_lerobot_v3(
        self,
        repo_files: list[str],
        rank: int,
        worker: int,
        workers: int,
        part: int,
        parts: int,
    ) -> Iterator[dict[str, Any]]:
        _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        if not episodes:
            raise DatasetNotFoundError(f"no episodes found in LeRobot v3 repo {self.repo_id!r}")
        if getattr(self.cfg, "max_episodes", None) is not None:
            episodes = episodes[: max(1, int(self.cfg.max_episodes))]

        logger.info(
            "streaming action-labeled egocentric dataset {} ({} episodes) (rank {}, worker {}/{})",
            self.repo_id, len(episodes), rank, worker + 1, workers,
        )
        worker_limit = None
        if self.cfg.max_samples is not None:
            worker_limit = self.cfg.max_samples // parts + (1 if part < (self.cfg.max_samples % parts) else 0)
            if worker_limit == 0:
                return

        yielded = 0
        skipped_no_language = 0
        parquet_cache: dict[str, dict[int, list[dict[str, Any]]]] = {}

        for ep_ordinal, ep in enumerate(episodes):
            if ep_ordinal % parts != part:
                continue
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            ep_idx = int(ep["episode_index"])
            ep_split = getattr(self, "episode_split", None)
            if ep_split is not None and not ep_split.includes(f"ego:{ep_idx}"):
                continue
            data_rel = f"data/chunk-{int(ep.get('data/chunk_index', 0)):03d}/file-{int(ep.get('data/file_index', 0)):03d}.parquet"
            vid_rel = f"{video_prefix}/chunk-{int(ep.get(f'{video_prefix}/chunk_index', 0)):03d}/file-{int(ep.get(f'{video_prefix}/file_index', 0)):03d}.mp4"
            from_ts = float(ep.get(f"{video_prefix}/from_timestamp", 0.0))
            to_ts = float(ep.get(f"{video_prefix}/to_timestamp", 1e9))
            ep_len = int(ep.get("length", 64))

            try:
                rows_by_ep = self._load_episode_rows(data_rel, parquet_cache)
                ep_rows = rows_by_ep.get(ep_idx, [])
                frames = self._decode_mp4_segment(vid_rel, from_ts, to_ts, expected_len=max(ep_len, len(ep_rows)))
            except Exception as exc:
                logger.warning("skipping unreadable egocentric episode {} ({}): {}", ep_idx, vid_rel, exc)
                continue

            task = self._episode_instruction(ep, ep_rows, task_lookup)
            if task is None:
                skipped_no_language += 1
                continue

            for sample in self._action_episode_windows(frames, ep_rows, task, session_key=(vid_rel, from_ts, to_ts)):
                if worker_limit is not None and yielded >= worker_limit:
                    if skipped_no_language:
                        logger.info(
                            "skipped {} egocentric episode(s) without language instructions (rank {}, worker {}/{})",
                            skipped_no_language, rank, worker + 1, workers,
                        )
                    return
                yield sample
                yielded += 1

        if skipped_no_language:
            logger.info(
                "skipped {} egocentric episode(s) without language instructions (rank {}, worker {}/{})",
                skipped_no_language, rank, worker + 1, workers,
            )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        from torch.utils.data import get_worker_info

        rank, world = self._rank_and_world()
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        part, parts = rank * workers + worker, world * workers

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            raise DatasetNotFoundError(f"cannot inspect egocentric dataset {self.repo_id!r}: {exc}") from exc

        if any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            yield from self._iter_lerobot_v3(repo_files, rank, worker, workers, part, parts)
            return

        try:
            stream = load_dataset(self.repo_id, self.egocentric_config, split="train", streaming=True)
        except Exception as exc:
            raise DatasetNotFoundError(
                f"cannot stream egocentric dataset {self.repo_id!r} ({self.egocentric_config}): {exc}"
            ) from exc

        logger.info(
            "streaming egocentric human video {} [config={}] (rank {}, worker {}/{})",
            self.repo_id, self.egocentric_config, rank, worker + 1, workers,
        )
        worker_limit = None
        if self.cfg.max_samples is not None:
            worker_limit = self.cfg.max_samples // parts + (1 if part < (self.cfg.max_samples % parts) else 0)
            if worker_limit == 0:
                return

        yielded = 0
        clip_ordinal = 0
        ep_limit = getattr(self.cfg, "max_episodes", None)
        used_episodes = 0
        for row in stream:
            if row.get("is_robot") is True or not row.get("frames"):
                continue
            is_mine = clip_ordinal % parts == part
            clip_ordinal += 1
            if not is_mine:
                continue
            if ep_limit is not None and used_episodes >= int(ep_limit):
                return
            try:
                frames = self._decode_video_frames(str(row["frames"]))
            except Exception as exc:
                logger.warning("skipping unreadable clip {}: {}", row["frames"], exc)
                continue
            used_episodes += 1
            for sample in self._clip_windows(frames, str(row.get("task") or "human hand manipulation")):
                if worker_limit is not None and yielded >= worker_limit:
                    return
                yield sample
                yielded += 1
