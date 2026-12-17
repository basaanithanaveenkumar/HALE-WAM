"""Streaming human egocentric hand manipulation datasets (action-labeled LeRobot v3.0 & EgoDex)."""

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

DEFAULT_EGOCENTRIC_REPO = "arete-robotics/egocentric-10k-actions-sample"


class StreamingEgocentricDataset(StreamingRobotDataset):
    """Streams human egocentric manipulation videos & hand actions from Hugging Face Hub.

    Supports two formats automatically:
    1. **LeRobot v3.0 action-labeled egocentric datasets** (default:
       ``arete-robotics/egocentric-10k-actions-sample``, or ``arete-robotics/egocentric-10k-actions``):
       streams ``meta/episodes/**/*.parquet``, seeks matching timestamp ranges in
       ``videos/observation.images.ego/chunk-*/file-*.mp4``, aligns per-frame 20-D bimanual
       hand EE poses (``observation.hands.ee``) and future ``action`` trajectories, and emits
       ``<halo_action>`` tokens with non-zero ``action_mask``.
    2. **Legacy clip-only egocentric video datasets** (e.g. ``jesbu1/egodex_rfm``):
       streams MP4 clips via ``datasets.load_dataset(..., streaming=True)`` for world-model
       and language pretraining with zeroed ``action_mask``.
    """

    def __init__(
        self,
        config: HFStreamingConfig,
        tokenizer: Any = None,
        egocentric_config: str = "default",
    ) -> None:
        super().__init__(config, tokenizer=tokenizer)
        self.repo_id = config.repo_id or DEFAULT_EGOCENTRIC_REPO
        self.egocentric_config = egocentric_config
        self._geocalib = None
        self._session_calibrations: dict[tuple, Any] = {}

    def _frames_to_tensors(self, raw_arrays: list[np.ndarray]) -> list[torch.Tensor]:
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
        return self._frames_to_tensors(raw_arrays)

    def _decode_mp4_segment(
        self,
        rel_path: str,
        from_timestamp: float,
        to_timestamp: float,
        expected_len: int,
    ) -> list[torch.Tensor]:
        import av
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(self.repo_id, rel_path, repo_type="dataset")
        raw_arrays: list[np.ndarray] = []
        with av.open(local) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 15.0)
            if from_timestamp > 0.25:
                container.seek(int(max(0.0, from_timestamp - 0.1) * av.time_base), any_frame=False)
            for idx, frame in enumerate(container.decode(video=0)):
                ts = float(frame.time) if frame.time is not None else float(idx) / fps
                if ts + 1e-3 < from_timestamp:
                    continue
                if ts - 1e-3 > to_timestamp or len(raw_arrays) >= expected_len:
                    break
                raw_arrays.append(frame.to_ndarray(format="rgb24"))
        return self._frames_to_tensors(raw_arrays)

    @staticmethod
    def _find_video_prefix(ep_row: dict[str, Any]) -> str | None:
        if "videos/observation.images.ego/chunk_index" in ep_row:
            return "videos/observation.images.ego"
        for key in ep_row:
            if key.startswith("videos/") and key.endswith("/chunk_index"):
                return key.removesuffix("/chunk_index")
        return None

    def _load_lerobot_v3_metadata(
        self, repo_files: list[str]
    ) -> tuple[list[str], dict[int, str], list[dict[str, Any]]]:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        ep_files = sorted(
            f for f in repo_files if f.startswith("meta/episodes/") and f.endswith(".parquet")
        )
        task_lookup: dict[int, str] = {}
        if "meta/tasks.parquet" in repo_files:
            tbl = pq.read_table(hf_hub_download(self.repo_id, "meta/tasks.parquet", repo_type="dataset"))
            for row in tbl.to_pylist():
                idx = row.get("task_index")
                text = row.get("task") or row.get("__index_level_0__")
                if idx is not None and text:
                    task_lookup[int(idx)] = str(text)

        episodes: list[dict[str, Any]] = []
        for ep_file in ep_files:
            ep_tbl = pq.read_table(hf_hub_download(self.repo_id, ep_file, repo_type="dataset"))
            episodes.extend(ep_tbl.to_pylist())
        return ep_files, task_lookup, episodes

    def _load_episode_rows(
        self,
        data_rel_path: str,
        cache: dict[str, dict[int, list[dict[str, Any]]]],
    ) -> dict[int, list[dict[str, Any]]]:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        if data_rel_path in cache:
            return cache[data_rel_path]
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))

        local = hf_hub_download(self.repo_id, data_rel_path, repo_type="dataset")
        want_cols = [
            col
            for col in ("episode_index", "frame_index", "task_index", "action", "observation.hands.ee", "observation.state")
            if col in pq.read_schema(local).names
        ]
        table = pq.read_table(local, columns=want_cols)
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in table.to_pylist():
            grouped.setdefault(int(row["episode_index"]), []).append(row)
        for rows in grouped.values():
            rows.sort(key=lambda r: int(r.get("frame_index", 0)))
        cache[data_rel_path] = grouped
        return grouped

    def _geocalib_estimator(self):
        """GeoCalib, built on first use inside the worker on the best available device (MPS on Mac)."""
        if self._geocalib is None:
            from Halo_VLA.camera import GeoCalibEstimator

            self._geocalib = GeoCalibEstimator(weights=self.cfg.geocalib_weights, device=None)
        return self._geocalib

    def _session_calibration(
        self, frames: list[torch.Tensor], indices: list[int], session_key: tuple | None
    ) -> tuple[Any, dict[int, int]]:
        """One GeoCalib pass per recording session, cached for the whole worker lifetime.

        Returns the session calibration and the row of ``cam_to_ego`` for each frame in
        ``indices``. Repeated passes over the same session reuse the cached result.
        """
        cached = self._session_calibrations.get(session_key) if session_key is not None else None
        if cached is not None and all(i in cached[1] for i in indices):
            return cached
        calibration = self._geocalib_estimator().estimate_session(
            self._to_uint8_rgb(frames, indices), self.cfg.img_size
        )
        rows = {frame_idx: row for row, frame_idx in enumerate(indices)}
        first_in_worker = not self._session_calibrations
        if session_key is not None:
            self._session_calibrations[session_key] = (calibration, rows)
        log = logger.info if first_in_worker else logger.debug
        log("GeoCalib session calibration over {} frames (source={})", len(indices), calibration.source)
        return calibration, rows

    def _to_uint8_rgb(self, frames: list[torch.Tensor], indices: list[int]) -> np.ndarray:
        """Undo the input normalisation of the chosen frames: ``[len(indices), H, W, 3]`` uint8."""
        mean = torch.tensor(self.cfg.img_mean).view(3, 1, 1)
        std = torch.tensor(self.cfg.img_std).view(3, 1, 1)
        rgb = torch.stack([frames[i] * std + mean for i in indices]).clamp(0, 1)  # [N, 3, H, W]
        return (rgb * 255).round().byte().permute(0, 2, 3, 1).numpy()

    def _action_episode_windows(
        self,
        frames: list[torch.Tensor],
        ep_rows: list[dict[str, Any]],
        task: str,
        session_key: tuple | None = None,
    ) -> Iterator[dict[str, Any]]:
        length = min(len(frames), len(ep_rows))
        if length < 2:
            return
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        if self.cfg.all_moments:
            first = 0
            last = max(0, length - 1 - p * stride)
            anchors = list(range(first, last + 1, max(1, stride)))
        else:
            anchors = [max(0, min((n - 1) * stride, length - 1))]

        def clamp(idx: int) -> int:
            return max(0, min(idx, length - 1))

        actions_arr = np.stack(
            [self._fit_vector(r.get("action") or [0.0], self.cfg.action_dim) for r in ep_rows[:length]]
        )
        act_tok_encoder = None
        if self.action_vocab is not None:
            from Halo_VLA.action_tokens.action_tokenizer import ActionTokenizer

            act_tok_encoder = ActionTokenizer.fit(actions_arr, bins=self.action_vocab.bins)
        states_arr = np.stack(
            [
                self._fit_vector(
                    r.get("observation.hands.ee")
                    if r.get("observation.hands.ee") is not None
                    else (r.get("observation.state") or [0.0]),
                    self.cfg.state_dim,
                )
                for r in ep_rows[:length]
            ]
        )

        # One measured camera geometry per recording session (GeoCalib), never a guessed field of view.
        calibration = None
        camera_rows: dict[int, int] = {}
        if self.cfg.camera_source != "none":
            needed = sorted({clamp(t - (n - 1 - j) * stride) for t in anchors for j in range(n)})
            calibration, camera_rows = self._session_calibration(frames, needed, session_key)

        for t in anchors:
            hist_idx = [clamp(t - (n - 1 - j) * stride) for j in range(n)]
            fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
            images = torch.stack([frames[i] for i in hist_idx])
            future_frames = torch.stack([frames[i] for i in fut_idx])

            act_indices = [t + k for k in range(self.cfg.action_horizon)]
            act_valid = [1 if i < length else 0 for i in act_indices]
            act_clamped = [clamp(i) for i in act_indices]
            actions = torch.from_numpy(actions_arr[act_clamped])
            action_mask = torch.tensor(act_valid, dtype=torch.long)
            states = torch.from_numpy(states_arr[t]).unsqueeze(0)

            action_text = ""
            if self.action_vocab is not None and act_tok_encoder is not None:
                steps = self.cfg.action_token_steps or self.cfg.action_horizon
                bins = act_tok_encoder.encode(actions[:steps].numpy())
                action_text = self.action_vocab.text(bins)

            img_tags = " ".join([self._image_tok] * images.size(0))
            wv_tokens = self._world_video_tok * p
            user_body = (
                f"{img_tags} {self._state_tok} Human egocentric hand demonstration: {task}\n"
                "Observe the human hand manipulation, predict the hand action trajectory and upcoming visual transition."
            )
            asst_body = f"Hand motion: {task}\n{wv_tokens}{self._action_tok}{action_text}"
            input_ids, attention_mask, labels = self._tokenise_cached(user_body, asst_body)
            camera = {}
            if calibration is not None:
                camera = {
                    "intrinsics": calibration.intrinsics.expand(len(hist_idx), 3, 3).clone(),
                    "cam_to_ego": calibration.cam_to_ego[[camera_rows[i] for i in hist_idx]],
                }
            yield {
                **camera,
                "images": images,
                "future_frames": future_frames,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": actions,
                "action_mask": action_mask,
                "states": states,
                "state_mask": torch.ones(1, dtype=torch.long),
                "num_images": images.size(0),
                "pad_token_id": self.pad_token_id,
            }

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

        logger.info(
            "streaming action-labeled egocentric dataset {} ({} episodes) (rank {}, worker {}/{})",
            self.repo_id,
            len(episodes),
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
        parquet_cache: dict[str, dict[int, list[dict[str, Any]]]] = {}

        for ep_ordinal, ep in enumerate(episodes):
            if ep_ordinal % parts != part:
                continue
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            ep_idx = int(ep["episode_index"])
            data_chunk = int(ep.get("data/chunk_index", 0))
            data_file = int(ep.get("data/file_index", 0))
            data_rel = f"data/chunk-{data_chunk:03d}/file-{data_file:03d}.parquet"

            vid_chunk = int(ep.get(f"{video_prefix}/chunk_index", 0))
            vid_file = int(ep.get(f"{video_prefix}/file_index", 0))
            vid_rel = f"{video_prefix}/chunk-{vid_chunk:03d}/file-{vid_file:03d}.mp4"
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

            raw_tasks = ep.get("tasks")
            if isinstance(raw_tasks, (list, tuple)) and raw_tasks:
                task = str(raw_tasks[0])
            elif ep_rows and ep_rows[0].get("task_index") is not None:
                task = task_lookup.get(int(ep_rows[0]["task_index"]), "human hand manipulation")
            else:
                task = "human hand manipulation"

            session_key = (vid_rel, from_ts, to_ts)
            for sample in self._action_episode_windows(frames, ep_rows, task, session_key=session_key):
                if worker_limit is not None and yielded >= worker_limit:
                    return
                yield sample
                yielded += 1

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

        # Legacy video-clip fallback (e.g. jesbu1/egodex_rfm).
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
