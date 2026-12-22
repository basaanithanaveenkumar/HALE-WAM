"""Streaming human egocentric hand manipulation datasets (action-labeled LeRobot v3.0 & EgoDex)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.core.exceptions import DatasetNotFoundError
from Halo_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Halo_VLA.data.datasets.horizon_sampler import HorizonWindowSampler

from .hf_streaming_config import HFStreamingConfig
from .hf_streaming_dataset import StreamingRobotDataset

DEFAULT_EGOCENTRIC_REPO = "arete-robotics/egocentric-10k-actions"


def _gated_repo_message(repo_id: str) -> str:
    return (
        f"{repo_id} is gated: run `huggingface-cli login` and accept the terms at "
        f"https://huggingface.co/datasets/{repo_id} (auto-approved), or set "
        "data.hf_stream.repo_id: arete-robotics/egocentric-10k-actions-sample"
    )


class StreamingEgocentricDataset(StreamingRobotDataset):
    """Streams human egocentric manipulation videos & hand actions from Hugging Face Hub.

    Supports two formats automatically:
    1. **LeRobot v3.0 action-labeled egocentric datasets** (default:
       ``arete-robotics/egocentric-10k-actions``, or the open Apache-2.0 sample
       ``arete-robotics/egocentric-10k-actions-sample``):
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
                from pathlib import Path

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

    def _frames_to_tensors(self, raw_arrays: list[np.ndarray]) -> list[torch.Tensor]:
        if not raw_arrays:
            return []
        if not getattr(self, "_video_hw_from_meta", False):
            self._video_hw = (int(raw_arrays[0].shape[0]), int(raw_arrays[0].shape[1]))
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
            if getattr(self, "_fps", None) is None and stream.average_rate:
                self._fps = float(stream.average_rate)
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

    @staticmethod
    def _parse_captions(obj: Any) -> dict[int, str]:
        """Extract ``{episode_index: instruction}`` from ``meta/captions.json``."""
        keys = ("instruction", "task", "caption", "description")

        def _extract_text(val: Any) -> str | None:
            if isinstance(val, str):
                text = val.strip()
                return text or None
            if isinstance(val, dict):
                for k in keys:
                    v = val.get(k)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
            return None

        parsed: dict[int, str] = {}
        if isinstance(obj, dict):
            for raw_idx, raw_val in obj.items():
                try:
                    ep_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                text = _extract_text(raw_val)
                if text:
                    parsed[ep_idx] = text
        elif isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict) or "episode_index" not in item:
                    continue
                try:
                    ep_idx = int(item["episode_index"])
                except (TypeError, ValueError):
                    continue
                text = _extract_text(item)
                if text:
                    parsed[ep_idx] = text
        return parsed

    def _episode_instruction(
        self,
        ep: dict[str, Any],
        ep_rows: list[dict[str, Any]],
        task_lookup: dict[int, str],
    ) -> str | None:
        """Resolve an episode's language instruction, or ``None`` if absent."""
        captions = getattr(self, "_captions", {})
        ep_idx = ep.get("episode_index")
        if ep_idx is not None:
            cap = captions.get(int(ep_idx))
            if isinstance(cap, str) and cap.strip():
                return cap.strip()
        raw_tasks = ep.get("tasks")
        if isinstance(raw_tasks, (list, tuple)) and raw_tasks:
            first = raw_tasks[0]
            if isinstance(first, str) and first.strip():
                return first.strip()
        if ep_rows and ep_rows[0].get("task_index") is not None:
            looked = task_lookup.get(int(ep_rows[0]["task_index"]))
            if isinstance(looked, str) and looked.strip():
                return looked.strip()
        return None

    def _load_lerobot_v3_metadata(
        self, repo_files: list[str]
    ) -> tuple[list[str], dict[int, str], list[dict[str, Any]]]:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        try:
            from huggingface_hub.errors import GatedRepoError
        except ImportError:
            from huggingface_hub.utils import GatedRepoError

        ep_files = sorted(
            f for f in repo_files if f.startswith("meta/episodes/") and f.endswith(".parquet")
        )
        try:
            if "meta/info.json" in repo_files:
                try:
                    info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
                    with open(info_path) as fh:
                        info = json.load(fh)
                    if info.get("fps") is not None:
                        self._fps = float(info["fps"])
                    features = info.get("features") or {}
                    self._has_intrinsics_column = "observation.intrinsics" in features
                    ego_shape = (features.get("observation.images.ego") or {}).get("shape")
                    if (
                        isinstance(ego_shape, (list, tuple))
                        and len(ego_shape) == 3
                        and int(ego_shape[2]) in (1, 3, 4)
                    ):
                        self._video_hw = (int(ego_shape[0]), int(ego_shape[1]))
                        self._video_hw_from_meta = True
                except GatedRepoError:
                    raise
                except Exception as exc:
                    logger.debug("could not read fps from meta/info.json for {}: {}", self.repo_id, exc)
            if "meta/captions.json" in repo_files:
                try:
                    cap_path = hf_hub_download(self.repo_id, "meta/captions.json", repo_type="dataset")
                    with open(cap_path) as fh:
                        self._captions = self._parse_captions(json.load(fh))
                except GatedRepoError:
                    raise
                except Exception as exc:
                    logger.debug("could not read meta/captions.json for {}: {}", self.repo_id, exc)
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
        except GatedRepoError as exc:
            raise DatasetNotFoundError(_gated_repo_message(self.repo_id)) from exc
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
            for col in (
                "episode_index",
                "frame_index",
                "task_index",
                "action",
                "observation.hands.ee",
                "observation.hands.valid",
                "observation.state",
                "observation.intrinsics",
            )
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

    def has_dataset_intrinsics(self) -> bool:
        """Return ``True`` when the dataset's ``meta/info.json`` declares ``observation.intrinsics``."""
        cached = getattr(self, "_has_intrinsics_column", None)
        if cached is not None:
            return bool(cached)
        from huggingface_hub import hf_hub_download

        try:
            from huggingface_hub.errors import GatedRepoError
        except ImportError:
            from huggingface_hub.utils import GatedRepoError

        try:
            info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
            with open(info_path) as fh:
                info = json.load(fh)
            features = info.get("features") or {}
            has_col = "observation.intrinsics" in features
            if info.get("fps") is not None:
                self._fps = float(info["fps"])
            ego_shape = (features.get("observation.images.ego") or {}).get("shape")
            if (
                isinstance(ego_shape, (list, tuple))
                and len(ego_shape) == 3
                and int(ego_shape[2]) in (1, 3, 4)
            ):
                self._video_hw = (int(ego_shape[0]), int(ego_shape[1]))
                self._video_hw_from_meta = True
            self._has_intrinsics_column = has_col
            return has_col
        except GatedRepoError as exc:
            raise DatasetNotFoundError(_gated_repo_message(self.repo_id)) from exc
        except Exception as exc:
            logger.debug("could not inspect observation.intrinsics in {}: {}", self.repo_id, exc)
            self._has_intrinsics_column = False
            return False

    def _intrinsics_from_rows(
        self, ep_rows: list[dict[str, Any]], indices: list[int]
    ) -> dict[str, torch.Tensor] | None:
        """Build rescaled ``3x3`` pinhole intrinsics and identity ``cam_to_ego`` from dataset rows.

        ``observation.intrinsics`` stores ``[fx, fy, cx, cy, k1, k2, k3, k4]`` in the source video's
        pixel coordinates (e.g. ``640x360``). We rescale ``(fx, fy, cx, cy)`` to ``img_size x img_size``;
        returns ``None`` if any requested row lacks valid positive focal lengths.
        """
        orig_h, orig_w = getattr(self, "_video_hw", (360, 640))
        if orig_h <= 0 or orig_w <= 0:
            return None
        sx = float(self.cfg.img_size) / float(orig_w)
        sy = float(self.cfg.img_size) / float(orig_h)
        k_list: list[torch.Tensor] = []
        for idx in indices:
            raw = ep_rows[idx].get("observation.intrinsics")
            if raw is None or len(raw) < 4:
                return None
            fx, fy, cx, cy = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
            if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0):
                return None
            k_list.append(
                torch.tensor(
                    [
                        [fx * sx, 0.0, cx * sx],
                        [0.0, fy * sy, cy * sy],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
            )
        intrinsics = torch.stack(k_list, dim=0)
        cam_to_ego = torch.eye(4, dtype=torch.float32).unsqueeze(0).expand(len(indices), 4, 4).clone()
        return {"intrinsics": intrinsics, "cam_to_ego": cam_to_ego}

    def iter_session_frames(self) -> Iterator[tuple[tuple[str, float, float], torch.Tensor]]:
        """Yield ``(session_key, frames [N, 3, H, W])`` once per unique LeRobot v3 session.

        Used to pre-run GeoCalib once in the main process before training starts so GeoCalib
        can be completely unloaded from VRAM during the training loop.
        """
        from huggingface_hub import HfApi

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.warning("cannot inspect {} for GeoCalib precalibration: {}", self.repo_id, exc)
            return
        if not any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            return

        try:
            _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        except DatasetNotFoundError:
            logger.error("{}", _gated_repo_message(self.repo_id))
            raise
        seen: set[tuple[str, float, float]] = set()
        n, stride = self.cfg.num_sample_frames, max(1, self.cfg.frame_stride)
        limit = self.cfg.max_samples

        for ep in episodes:
            if limit is not None and len(seen) >= limit:
                return
            if self._episode_instruction(ep, [], task_lookup) is None:
                continue
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            vid_chunk = int(ep.get(f"{video_prefix}/chunk_index", 0))
            vid_file = int(ep.get(f"{video_prefix}/file_index", 0))
            vid_rel = f"{video_prefix}/chunk-{vid_chunk:03d}/file-{vid_file:03d}.mp4"
            from_ts = float(ep.get(f"{video_prefix}/from_timestamp", 0.0))
            to_ts = float(ep.get(f"{video_prefix}/to_timestamp", 1e9))
            session_key = (vid_rel, from_ts, to_ts)
            if session_key in seen:
                continue
            ep_len = int(ep.get("length", 64))
            sampler = self._sampler()
            if sampler is not None:
                decode_len = min(ep_len, max(self._history_indices(0, ep_len)) + 1)
            else:
                decode_len = ep_len
            try:
                frames = self._decode_mp4_segment(vid_rel, from_ts, to_ts, expected_len=decode_len)
            except Exception as exc:
                logger.warning("skipping unreadable egocentric video {} during precalibration: {}", vid_rel, exc)
                continue
            if not frames:
                continue
            length = len(frames)
            if sampler is not None:
                t = 0
            else:
                t = max(0, min((n - 1) * stride, length - 1))
            hist_idx = self._history_indices(t, length)
            seen.add(session_key)
            yield session_key, torch.stack([frames[i] for i in hist_idx])

    def _geocalib_estimator(self):
        """GeoCalib, built on first use inside the worker on the best available device (MPS on Mac)."""
        if self._geocalib is None:
            from Halo_VLA.data.camera import GeoCalibEstimator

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

    def _sampler(self) -> HorizonWindowSampler | None:
        """Return a :class:`HorizonWindowSampler` when prediction horizon and fps are known."""
        pred_s = getattr(self.cfg, "prediction_horizon_seconds", None)
        fps = getattr(self, "_fps", None)
        if not pred_s or pred_s <= 0 or not fps or fps <= 0:
            return None
        return HorizonWindowSampler(
            fps=float(fps),
            prediction_horizon_seconds=float(pred_s),
            history_horizon_seconds=getattr(self.cfg, "history_horizon_seconds", None),
            stride_horizon_seconds=getattr(self.cfg, "stride_horizon_seconds", None),
            num_sample_frames=self.cfg.num_sample_frames,
            num_predict_frames=self.cfg.num_predict_frames,
            action_horizon=self.cfg.action_horizon,
            fallback_frame_stride=max(1, self.cfg.frame_stride),
        )

    def _history_indices(self, t: int, length: int) -> list[int]:
        """Return clamped context frame indices ending at anchor ``t``."""
        sampler = self._sampler()
        if sampler is not None:
            return sampler.history_indices(t, length)
        n = self.cfg.num_sample_frames
        stride = max(1, self.cfg.frame_stride)

        def clamp(idx: int) -> int:
            return max(0, min(idx, length - 1))

        return [clamp(t - (n - 1 - j) * stride) for j in range(n)]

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
        sampler = self._sampler()
        multi_state = bool(
            getattr(self.cfg, "history_horizon_seconds", None)
            and float(self.cfg.history_horizon_seconds) > 0
        )
        if sampler is not None:
            anchors = sampler.anchors(length, require_full_horizon=True)
            if not anchors:
                return
            if not getattr(self, "_timing_logged", False):
                fps = sampler.fps
                pred_s = sampler.prediction_horizon_seconds
                hist_s = float(sampler.history_horizon_seconds) if sampler.has_history_horizon else 0.0
                stride_s = (
                    float(sampler.stride_horizon_seconds)
                    if sampler.stride_horizon_seconds and sampler.stride_horizon_seconds > 0
                    else pred_s
                )
                act_dt = pred_s / max(1, self.cfg.action_horizon)
                fut_s = [
                    f"{HorizonWindowSampler.round_half_up((j + 1) * sampler.pred_frame_step) / fps:.2f}"
                    for j in range(p)
                ]
                logger.info(
                    "egocentric horizons @ {} fps: prediction={:.2f}s ({} actions every {:.3f}s, "
                    "{} future frames at +[{}]s), history={:.2f}s ({} frames/{} states), stride={:.2f}s ({} frames)",
                    fps,
                    pred_s,
                    self.cfg.action_horizon,
                    act_dt,
                    p,
                    ", ".join(fut_s),
                    hist_s,
                    n,
                    n if multi_state else 1,
                    stride_s,
                    sampler.stride_frames,
                )
                self._timing_logged = True
        else:
            if self.cfg.all_moments:
                first = 0
                last = max(0, length - 1 - p * stride)
                anchors = list(range(first, last + 1, stride))
            else:
                anchors = [max(0, min((n - 1) * stride, length - 1))]

        def clamp(idx: int) -> int:
            return max(0, min(idx, length - 1))

        actions_arr = np.stack(
            [EmbodimentSlots.pack(r.get("action") or [0.0], "egocentric", self.cfg.action_dim) for r in ep_rows[:length]]
        )
        act_tok_encoder = None
        if self.action_vocab is not None:
            from Halo_VLA.data.action_tokens.action_tokenizer import ActionTokenizer

            act_tok_encoder = ActionTokenizer.fit(actions_arr, bins=self.action_vocab.bins)
        states_arr = np.stack(
            [
                EmbodimentSlots.pack(
                    r.get("observation.hands.ee")
                    if r.get("observation.hands.ee") is not None
                    else (r.get("observation.state") or [0.0]),
                    "egocentric",
                    self.cfg.state_dim,
                )
                for r in ep_rows[:length]
            ]
        )

        has_hand_valid = any(
            ep_rows[idx].get("observation.hands.valid") is not None for idx in range(length)
        )
        act_hand_valid: np.ndarray | None = None
        if has_hand_valid:
            # row[i]["action"] is next-frame hand EE target row[i + 1]["observation.hands.ee"].
            valid_rows = []
            for idx in range(length):
                nxt = min(idx + 1, length - 1)
                raw_v = ep_rows[nxt].get("observation.hands.valid")
                if raw_v is None or len(raw_v) < 2:
                    valid_rows.append([True, True])
                else:
                    valid_rows.append([float(raw_v[0]) > 0.5, float(raw_v[1]) > 0.5])
            act_hand_valid = np.asarray(valid_rows, dtype=bool)

        # Prefer dataset intrinsics; fall back to one GeoCalib pass per session only if rows lack them.
        rows_have_intrinsics = any(
            ep_rows[idx].get("observation.intrinsics") is not None for idx in range(length)
        )
        calibration = None
        camera_rows: dict[int, int] = {}
        run_in_worker = getattr(self, "run_geocalib_in_workers", True)
        if self.cfg.camera_source != "none" and not rows_have_intrinsics and run_in_worker:
            needed = sorted({idx for t in anchors for idx in self._history_indices(t, length)})
            calibration, camera_rows = self._session_calibration(frames, needed, session_key)

        for t in anchors:
            hist_idx = self._history_indices(t, length)
            if sampler is not None:
                fut_idx = sampler.future_indices(t, length)
                interp_actions, act_valid = sampler.interpolate_actions(
                    actions_arr, t, hand_valid=act_hand_valid
                )
                actions = torch.from_numpy(interp_actions)
                action_mask = torch.from_numpy(act_valid).long()
            else:
                fut_idx = [clamp(t + (j + 1) * stride) for j in range(p)]
                act_indices = [t + k for k in range(self.cfg.action_horizon)]
                if act_hand_valid is not None:
                    act_valid = [
                        1 if (i < length and bool(act_hand_valid[i].any())) else 0
                        for i in act_indices
                    ]
                else:
                    act_valid = [1 if i < length else 0 for i in act_indices]
                act_clamped = [clamp(i) for i in act_indices]
                actions = torch.from_numpy(actions_arr[act_clamped])
                action_mask = torch.tensor(act_valid, dtype=torch.long)
            images = torch.stack([frames[i] for i in hist_idx])
            future_frames = torch.stack([frames[i] for i in fut_idx])
            if multi_state:
                states = torch.from_numpy(states_arr[hist_idx])
                state_mask = torch.ones(len(hist_idx), dtype=torch.long)
                state_tags = " ".join([self._state_tok] * len(hist_idx))
            else:
                states = torch.from_numpy(states_arr[t]).unsqueeze(0)
                state_mask = torch.ones(1, dtype=torch.long)
                state_tags = self._state_tok

            action_text = ""
            if self.action_vocab is not None and act_tok_encoder is not None:
                steps = self.cfg.action_token_steps or self.cfg.action_horizon
                bins = act_tok_encoder.encode(actions[:steps].numpy())
                action_text = self.action_vocab.text(bins)

            img_tags = self.prompt_template.format_camera_tokens(
                ("ego_cam",), images.size(0), self._image_tok
            )
            wv_tokens = self._world_video_tok * p
            user_body = (
                f"{img_tags} {state_tags} Human egocentric hand demonstration: {task}\n"
                "Observe the human hand manipulation, predict the hand action trajectory and upcoming visual transition."
            )
            asst_body = f"Hand motion: {task}\n{wv_tokens}{self._action_tok}{action_text}"
            input_ids, attention_mask, labels = self._tokenise_cached(user_body, asst_body)
            camera: dict[str, Any] = {}
            if self.cfg.camera_source != "none":
                native_cam = self._intrinsics_from_rows(ep_rows, hist_idx) if rows_have_intrinsics else None
                if native_cam is not None:
                    camera = native_cam
                elif calibration is not None:
                    camera = {
                        "intrinsics": calibration.intrinsics.expand(len(hist_idx), 3, 3).clone(),
                        "cam_to_ego": calibration.cam_to_ego[[camera_rows[i] for i in hist_idx]],
                    }
                elif session_key is not None:
                    camera = {"session_key": session_key}
            dino_key = (
                f"{self.repo_id}|{session_key[0]}|{session_key[1]:.3f}|{t}|{p}|{self.cfg.img_size}"
                if session_key is not None
                else None
            )
            sample = {
                **camera,
                "images": images,
                "future_frames": future_frames,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "actions": actions,
                "action_mask": action_mask,
                "action_dim_mask": EmbodimentSlots.mask("egocentric", self.cfg.action_dim),
                "states": states,
                "state_mask": state_mask,
                "num_images": images.size(0),
                "pad_token_id": self.pad_token_id,
            }
            if dino_key is not None:
                sample["dino_key"] = dino_key
                sample["depth_key"] = dino_key
            yield sample

    def iter_dino_future_frames(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield ``(dino_key, future_frames [P, 3, H, W])`` for main-process DINOv2 precompute."""
        from huggingface_hub import HfApi

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.warning("cannot inspect {} for DINOv2 precompute: {}", self.repo_id, exc)
            return
        if not any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            return

        _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        if getattr(self.cfg, "max_episodes", None) is not None:
            episodes = episodes[: max(1, int(self.cfg.max_episodes))]
        p, stride = self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        sampler = self._sampler()
        limit = self.cfg.max_samples
        yielded = 0

        for ep in episodes:
            if limit is not None and yielded >= limit:
                return
            if self._episode_instruction(ep, [], task_lookup) is None:
                continue
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            vid_chunk = int(ep.get(f"{video_prefix}/chunk_index", 0))
            vid_file = int(ep.get(f"{video_prefix}/file_index", 0))
            vid_rel = f"{video_prefix}/chunk-{vid_chunk:03d}/file-{vid_file:03d}.mp4"
            from_ts = float(ep.get(f"{video_prefix}/from_timestamp", 0.0))
            to_ts = float(ep.get(f"{video_prefix}/to_timestamp", 1e9))
            session_key = (vid_rel, from_ts, to_ts)
            ep_len = int(ep.get("length", 64))
            try:
                frames = self._decode_mp4_segment(vid_rel, from_ts, to_ts, expected_len=ep_len)
            except Exception as exc:
                logger.warning("skipping unreadable egocentric video {} during DINOv2 precompute: {}", vid_rel, exc)
                continue
            if len(frames) < 2:
                continue
            length = len(frames)
            if sampler is not None:
                anchors = sampler.anchors(length, require_full_horizon=True)
                if not anchors:
                    continue
            else:
                anchors = [0] if not self.cfg.all_moments else list(range(0, max(1, length - p * stride), max(1, stride)))
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
                if sampler is not None:
                    fut_idx = sampler.future_indices(t, length)
                else:
                    fut_idx = [max(0, min(t + (j + 1) * stride, length - 1)) for j in range(p)]
                key = f"{self.repo_id}|{session_key[0]}|{session_key[1]:.3f}|{t}|{p}|{self.cfg.img_size}"
                yield key, torch.stack([frames[i] for i in fut_idx], dim=0)
                yielded += 1

    def iter_depth_frames(self) -> Iterator[tuple[str, torch.Tensor, torch.Tensor]]:
        """Yield ``(depth_key, present_frame [3, H, W], future_frames [P, 3, H, W])`` for offline DA3 precompute."""
        from huggingface_hub import HfApi

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.warning("cannot inspect {} for DA3 depth precompute: {}", self.repo_id, exc)
            return
        if not any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            return

        _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        if getattr(self.cfg, "max_episodes", None) is not None:
            episodes = episodes[: max(1, int(self.cfg.max_episodes))]
        p, stride = self.cfg.num_predict_frames, max(1, self.cfg.frame_stride)
        sampler = self._sampler()
        limit = self.cfg.max_samples
        yielded = 0

        for ep in episodes:
            if limit is not None and yielded >= limit:
                return
            if self._episode_instruction(ep, [], task_lookup) is None:
                continue
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            vid_chunk = int(ep.get(f"{video_prefix}/chunk_index", 0))
            vid_file = int(ep.get(f"{video_prefix}/file_index", 0))
            vid_rel = f"{video_prefix}/chunk-{vid_chunk:03d}/file-{vid_file:03d}.mp4"
            from_ts = float(ep.get(f"{video_prefix}/from_timestamp", 0.0))
            to_ts = float(ep.get(f"{video_prefix}/to_timestamp", 1e9))
            session_key = (vid_rel, from_ts, to_ts)
            ep_len = int(ep.get("length", 64))
            try:
                frames = self._decode_mp4_segment(vid_rel, from_ts, to_ts, expected_len=ep_len)
            except Exception as exc:
                logger.warning("skipping unreadable egocentric video {} during DA3 depth precompute: {}", vid_rel, exc)
                continue
            if len(frames) < 2:
                continue
            length = len(frames)
            if sampler is not None:
                anchors = sampler.anchors(length, require_full_horizon=True)
                if not anchors:
                    continue
            else:
                anchors = [0] if not self.cfg.all_moments else list(range(0, max(1, length - p * stride), max(1, stride)))
            for t in anchors:
                if limit is not None and yielded >= limit:
                    return
                if sampler is not None:
                    fut_idx = sampler.future_indices(t, length)
                else:
                    fut_idx = [max(0, min(t + (j + 1) * stride, length - 1)) for j in range(p)]
                key = f"{self.repo_id}|{session_key[0]}|{session_key[1]:.3f}|{t}|{p}|{self.cfg.img_size}"
                present = frames[max(0, min(t, length - 1))]
                yield key, present, torch.stack([frames[i] for i in fut_idx], dim=0)
                yielded += 1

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

            img_tags = self.prompt_template.format_camera_tokens(
                ("ego_cam",), images.size(0), self._image_tok
            )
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
                "action_dim_mask": EmbodimentSlots.mask("egocentric", self.cfg.action_dim),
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
        if getattr(self.cfg, "max_episodes", None) is not None:
            episodes = episodes[: max(1, int(self.cfg.max_episodes))]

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

            task = self._episode_instruction(ep, ep_rows, task_lookup)
            if task is None:
                skipped_no_language += 1
                continue

            session_key = (vid_rel, from_ts, to_ts)
            for sample in self._action_episode_windows(frames, ep_rows, task, session_key=session_key):
                if worker_limit is not None and yielded >= worker_limit:
                    if skipped_no_language:
                        logger.info(
                            "skipped {} egocentric episode(s) without language instructions (rank {}, worker {}/{})",
                            skipped_no_language,
                            rank,
                            worker + 1,
                            workers,
                        )
                    return
                yield sample
                yielded += 1

        if skipped_no_language:
            logger.info(
                "skipped {} egocentric episode(s) without language instructions (rank {}, worker {}/{})",
                skipped_no_language,
                rank,
                worker + 1,
                workers,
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
        ep_limit = getattr(self.cfg, "max_episodes", None)
        used_episodes = 0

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
            if ep_limit is not None and used_episodes >= int(ep_limit):
                return
            try:
                frames = self._decode_video_frames(str(rel_path))
            except Exception as exc:
                logger.warning("skipping unreadable clip {}: {}", rel_path, exc)
                continue
            used_episodes += 1
            task = str(row.get("task") or "human hand manipulation")
            for sample in self._clip_windows(frames, task):
                if worker_limit is not None and yielded >= worker_limit:
                    return
                yield sample
                yielded += 1

    def sample_episode(self, max_frames: int = 120, episode_index: int = 0) -> dict[str, Any] | None:
        """Return uint8 RGB frames, packed states, actions, native FPS, and instruction for one episode."""
        from huggingface_hub import HfApi

        try:
            repo_files = HfApi().list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.debug("egocentric sample_episode repo inspect failed: {}", exc)
            return None
        if not any(f.startswith("meta/episodes/") and f.endswith(".parquet") for f in repo_files):
            return None
        _, task_lookup, episodes = self._load_lerobot_v3_metadata(repo_files)
        if not episodes:
            return None
        start_ep = max(0, min(int(episode_index), len(episodes) - 1))
        ordered = episodes[start_ep:] + episodes[:start_ep]
        mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)

        for ep in ordered[:8]:
            video_prefix = self._find_video_prefix(ep)
            if video_prefix is None:
                continue
            ep_idx = int(ep["episode_index"])
            ep_split = getattr(self, "episode_split", None)
            if ep_split is not None and not ep_split.includes(f"ego:{ep_idx}"):
                continue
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
                rows_by_ep = self._load_episode_rows(data_rel, {})
                ep_rows = rows_by_ep.get(ep_idx, [])
                frames_t = self._decode_mp4_segment(
                    vid_rel, from_ts, to_ts, expected_len=min(max_frames, max(ep_len, len(ep_rows)))
                )
            except Exception:
                continue
            task = self._episode_instruction(ep, ep_rows, task_lookup)
            if not task or not frames_t:
                continue
            length = min(len(frames_t), len(ep_rows), max(1, int(max_frames)))
            rgb_frames = [
                (
                    ((frames_t[i].detach().cpu().float() * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0)
                    .round()
                    .astype(np.uint8)
                )
                for i in range(length)
            ]
            states_arr = np.stack(
                [EmbodimentSlots.pack(r.get("observation.hands.ee") or [0.0], "egocentric", self.cfg.state_dim) for r in ep_rows[:length]],
                axis=0,
            )
            actions_arr = np.stack(
                [EmbodimentSlots.pack(r.get("action") or [0.0], "egocentric", self.cfg.action_dim) for r in ep_rows[:length]],
                axis=0,
            )
            return {
                "frames": rgb_frames,
                "states": states_arr,
                "actions": actions_arr,
                "action_dim_mask": EmbodimentSlots.mask("egocentric", self.cfg.action_dim).numpy(),
                "instruction": task,
                "task": "egocentric_hand",
                "dataset_label": self.repo_id,
                "fps": int(round(float(getattr(self, "_fps", 30.0) or 30.0))),
            }
        return None
