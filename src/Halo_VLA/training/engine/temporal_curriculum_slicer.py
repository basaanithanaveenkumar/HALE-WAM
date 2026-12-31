"""Slices cached future tensors according to the active TemporalCurriculum phase."""

from __future__ import annotations

import random
from typing import Any

import torch
from loguru import logger

FUTURE_CURRICULUM_KEYS: tuple[str, ...] = (
    "future_frames",
    "future_geometry",
    "future_valid",
    "future_dino_targets",
    "future_depth_residual",
    "future_optical_flow",
    "future_ego_motion",
    "future_all_camera_ego_motion",
)


class TemporalCurriculumSlicer:
    """Applies progressive temporal horizon slicing to training batches."""

    def __init__(self, curriculum: Any, total_epochs: int, seed: int = 0) -> None:
        self._curriculum = curriculum  # optional TemporalCurriculum instance
        self._total_epochs = max(1, int(total_epochs))  # avoid division by zero
        self._rng = random.Random(seed)  # deterministic frame selection rng
        self._last_phase: str | None = None  # track phase transitions for logging

    def apply(self, batch: dict[str, Any], epoch: int, batch_index: int, total_batches: int) -> dict[str, Any]:
        """Slice cached future tensors according to the active curriculum phase."""
        if self._curriculum is None or "future_frames" not in batch:
            return batch
        progress = ((epoch - 1) + (batch_index - 1) / max(1, total_batches)) / self._total_epochs
        phase = self._curriculum.phase_name_for_progress(progress)
        if phase != self._last_phase:
            logger.info(
                "TemporalCurriculum phase -> {} (epoch={}, step={}/{}, progress={:.3f})",
                phase,
                epoch,
                batch_index,
                total_batches,
                progress,
            )
            self._last_phase = phase
        full_frames = int(batch["future_frames"].size(1))  # number of cached future frames
        indices = self._curriculum.select_future_indices(progress, full_frames, rng=self._rng)
        if indices == list(range(full_frames)):
            return batch
        idx_tensor = torch.tensor(indices, device=batch["future_frames"].device, dtype=torch.long)
        sliced = dict(batch)  # shallow copy to avoid mutating caller dict
        for key in FUTURE_CURRICULUM_KEYS:
            value = sliced.get(key)
            if torch.is_tensor(value) and value.dim() >= 2 and value.size(1) == full_frames:
                sliced[key] = value.index_select(1, idx_tensor)  # gather selected time steps
        return sliced
