"""Episode parquet reading, PyAV video decoding, and temporal windowing mixin for DROID."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError


class DroidEpisodeReaderMixin:
    """Reads DROID per-episode parquet files, decodes MP4 frames via PyAV, and slices windows.

    Mixed into :class:`DROIDDataset`; relies on attributes set in ``__init__``.
    """

    def _load_episode_parquet(self, data_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
        """Parse a per-episode parquet file into ``(actions [T, D_a], states [T, D_s], length)``."""
        try:
            import pyarrow.parquet as pq
        except ImportError:
            logger.warning("pyarrow not available; returning dummy actions/states.")
            return (
                np.zeros((0, self.cfg.action_dim), np.float32),
                np.zeros((0, self.cfg.state_dim), np.float32),
                0,
            )

        if not data_path.is_file():
            return (
                np.zeros((0, self.cfg.action_dim), np.float32),
                np.zeros((0, self.cfg.state_dim), np.float32),
                0,
            )

        try:
            table = pq.read_table(data_path)
        except Exception as exc:
            logger.warning("Could not read {}: {}", data_path, exc)
            return (
                np.zeros((0, self.cfg.action_dim), np.float32),
                np.zeros((0, self.cfg.state_dim), np.float32),
                0,
            )

        num_rows = table.num_rows
        names = set(table.schema.names)

        action_col = next((c for c in ("action", "action.cartesian_velocity", "actions") if c in names), None)
        acts = self._nested_to_array(table[action_col].to_pylist(), num_rows) if action_col else np.zeros((num_rows, 0), np.float32)
        d_act = self.cfg.action_dim
        if acts.shape[1] >= d_act:
            acts = acts[:, :d_act]
        else:
            acts = np.concatenate([acts, np.zeros((num_rows, d_act - acts.shape[1]), np.float32)], axis=1)

        state_col = next((c for c in ("observation.state", "state", "observation.robot_state") if c in names), None)
        sts = self._nested_to_array(table[state_col].to_pylist(), num_rows) if state_col else np.zeros((num_rows, 0), np.float32)
        d_state = self.cfg.state_dim
        if sts.shape[1] >= d_state:
            sts = sts[:, :d_state]
        else:
            sts = np.concatenate([sts, np.zeros((num_rows, d_state - sts.shape[1]), np.float32)], axis=1)

        return acts.astype(np.float32), sts.astype(np.float32), num_rows

    @staticmethod
    def _nested_to_array(rows: list[Any], num_rows: int) -> np.ndarray:
        """Convert scalar or vector parquet rows to ``float32 [num_rows, D]``."""
        if not rows:
            return np.zeros((num_rows, 1), np.float32)
        if isinstance(rows[0], (int, float)):
            return np.array(rows, dtype=np.float32).reshape(num_rows, 1)
        try:
            arr = np.array(rows, dtype=np.float32)
            return arr.reshape(num_rows, 1) if arr.ndim == 1 else arr
        except (ValueError, TypeError):
            maxd = max((len(r) if isinstance(r, (list, tuple)) else 1) for r in rows)
            out = np.zeros((num_rows, maxd), np.float32)
            for i, r in enumerate(rows):
                if isinstance(r, (list, tuple)):
                    d = min(len(r), maxd)
                    out[i, :d] = r[:d]
                else:
                    out[i, 0] = float(r)
            return out

    def _get_video_length(self, video_path: Path) -> int:
        """Return frame count without full pixel decode."""
        try:
            import av

            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                if stream.frames and stream.frames > 0:
                    return int(stream.frames)
                if stream.duration and stream.average_rate:
                    seconds = float(stream.duration * stream.time_base)
                    rate = float(stream.average_rate)
                    if seconds > 0 and rate > 0:
                        return max(1, round(seconds * rate))
                return max(sum(1 for packet in container.demux(stream) if packet.size > 0), 1)
        except Exception as exc:
            logger.warning("Could not get length of {}: {}", video_path, exc)
            return 0

    def _read_frames_at_indices(self, video_path: Path, indices: Sequence[int]) -> list[torch.Tensor]:
        """Decode specific frame indices using PyAV with a sequential counter."""
        try:
            import av
        except ImportError as exc:
            from hale_core.exceptions import MissingDependencyError

            raise MissingDependencyError("av", "PyAV decodes DROID videos: pip install av") from exc

        blank = torch.zeros(3, self.cfg.img_size, self.cfg.img_size)
        if not video_path.is_file():
            return [blank.clone() for _ in indices]

        try:
            container = av.open(str(video_path))
        except Exception as exc:
            logger.warning("Cannot open {}: {}", video_path, exc)
            return [blank.clone() for _ in indices]

        stream = container.streams.video[0]
        required = {int(i) for i in indices}
        frame_map: dict[int, torch.Tensor] = {}
        counter = 0

        for packet in container.demux(stream):
            for frame in packet.decode():
                if counter in required:
                    frame_map[counter] = self.img_transform(frame.to_image().convert("RGB"))
                    required.discard(counter)
                    if not required:
                        break
                counter += 1
            if not required:
                break

        container.close()
        return [frame_map.get(int(i), blank.clone()) for i in indices]

    def _dummy_frames(self, n: int) -> torch.Tensor:
        return torch.zeros(n, 3, self.cfg.img_size, self.cfg.img_size)

    def _episode_length(self, episode: dict[str, Any]) -> int:
        """Frames in an episode: metadata, then parquet row count, then the video itself."""
        length = int(episode["length"] or 0)
        if length == 0 and episode["data_path"].is_file():
            try:
                import pyarrow.parquet as pq

                length = pq.read_metadata(episode["data_path"]).num_rows
            except (ImportError, OSError, ValueError) as exc:
                logger.debug("cannot read row count of {}: {}", episode["data_path"], exc)
        if length == 0 and episode["video_path"].is_file():
            length = self._get_video_length(episode["video_path"])
        episode["length"] = length
        return length

    def _anchors(self, episode: dict[str, Any]) -> list[int]:
        """The moments ``t`` of an episode whose history and future both fit inside it."""
        length = self._episode_length(episode)
        if self.cfg.all_moments:
            return list(range(max(length, 1)))
        first = (self.cfg.num_sample_frames - 1) * self.cfg.frame_stride
        last = length - 1 - self.cfg.num_predict_frames * self.cfg.frame_stride
        return list(range(first, last + 1)) if last >= first else [max(0, min(first, length - 1))]

    def _window(self, t: int, length: int) -> tuple[list[int], list[int]]:
        """``(history indices ending at t, future indices)``, clamped to the episode."""
        n, p, stride = self.cfg.num_sample_frames, self.cfg.num_predict_frames, self.cfg.frame_stride
        limit = max(length - 1, 0)
        hist = [max(0, min(t - (n - 1 - j) * stride, limit)) for j in range(n)]
        fut = [max(0, min(t + (j + 1) * stride, limit)) for j in range(p)]
        return hist, fut

    def _frames(self, video_path: Path, indices: Sequence[int]) -> torch.Tensor:
        """Frames of one episode; decoded once and cached in memory unless ``frame_store`` is set."""
        if self.frame_store is not None:
            return self.frame_store.get(video_path, indices)
        if video_path not in self._frame_cache:
            length = self._get_video_length(video_path)
            if length == 0:
                raise DatasetNotFoundError(f"cannot read any frame of {video_path}")
            self._frame_cache[video_path] = self._read_frames_at_indices(video_path, range(length))
        frames = self._frame_cache[video_path]
        return torch.stack([frames[min(i, len(frames) - 1)] for i in indices])
