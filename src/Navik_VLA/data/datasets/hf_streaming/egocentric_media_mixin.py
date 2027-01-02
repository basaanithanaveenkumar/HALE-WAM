"""Video decoding, GeoCalib session calibration, and horizon sampling mixin."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from Navik_VLA.data.datasets.horizon_sampler import HorizonWindowSampler


class EgocentricMediaMixin:
    """MP4 frame decoding, GeoCalib calibration, and temporal index sampling.

    Mixed into :class:`StreamingEgocentricDataset`; relies on attributes set in ``__init__``.
    """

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

    def _geocalib_estimator(self):
        """GeoCalib, built on first use inside the worker on the best available device."""
        if self._geocalib is None:
            from Navik_VLA.data.camera import GeoCalibEstimator

            self._geocalib = GeoCalibEstimator(weights=self.cfg.geocalib_weights, device=None)
        return self._geocalib

    def _session_calibration(
        self, frames: list[torch.Tensor], indices: list[int], session_key: tuple | None
    ) -> tuple[Any, dict[int, int]]:
        """One GeoCalib pass per recording session, cached for the whole worker lifetime."""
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
        """Undo input normalisation: ``[len(indices), H, W, 3]`` uint8."""
        mean = torch.tensor(self.cfg.img_mean).view(3, 1, 1)
        std = torch.tensor(self.cfg.img_std).view(3, 1, 1)
        rgb = torch.stack([frames[i] * std + mean for i in indices]).clamp(0, 1)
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
        return [max(0, min(t - (n - 1 - j) * stride, length - 1)) for j in range(n)]
