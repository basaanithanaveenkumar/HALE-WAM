"""3-phase combined Horizon Curriculum and Variable-dt temporal schedule."""

from __future__ import annotations

import random

from Navik_VLA.core.config.sections.data.temporal_curriculum_config import (
    TemporalCurriculumConfig,
)
from Navik_VLA.core.registry import SCHEDULES


class TemporalCurriculum:
    """Computes active future-frame count and frame spacing ``dt`` for each epoch."""

    def __init__(self, config: TemporalCurriculumConfig) -> None:
        self.config = config

    def phase_name_for_progress(self, progress: float) -> str:
        """Return ``'warmup_short'``, ``'full_variable_dt'``, ``'cooldown_eval_dt'``, or ``'disabled'``."""
        if not self.config.enabled:
            return "disabled"
        clamped = max(0.0, min(1.0, float(progress)))
        if clamped < self.config.warmup_fraction:
            return "warmup_short"
        if clamped >= 1.0 - self.config.cooldown_fraction:
            return "cooldown_eval_dt"
        return "full_variable_dt"

    def active_frames_for_progress(self, progress: float, full_frames: int) -> int:
        """Return the number of future frames to supervise at normalized ``progress`` in ``[0, 1]``."""
        if not self.config.enabled or not self.config.horizon_curriculum_enabled:
            return int(full_frames)
        if self.phase_name_for_progress(progress) == "warmup_short":
            return min(int(full_frames), int(self.config.short_horizon_frames))
        return int(full_frames)

    def sample_dt_for_progress(
        self,
        progress: float,
        rng: random.Random | None = None,
    ) -> float:
        """Sample physical frame spacing ``dt`` (seconds) at normalized ``progress`` in ``[0, 1]``."""
        if not self.config.enabled or not self.config.variable_dt_enabled:
            return float(self.config.eval_dt_seconds)
        phase = self.phase_name_for_progress(progress)
        if phase == "cooldown_eval_dt":
            return float(self.config.eval_dt_seconds)
        choices = (
            self.config.phase1_dt_choices
            if phase == "warmup_short"
            else self.config.phase2_dt_choices
        )
        chooser = rng.choice if rng is not None else random.choice
        return float(chooser(choices))

    def select_future_indices(
        self,
        progress: float,
        full_frames: int,
        rng: random.Random | None = None,
    ) -> list[int]:
        """Select future-frame indices from an ``eval_dt_seconds``-spaced sequence."""
        full = int(full_frames)
        if not self.config.enabled or full <= 1:
            return list(range(full))
        active = self.active_frames_for_progress(progress, full)
        dt = self.sample_dt_for_progress(progress, rng=rng)
        if active == full and abs(dt - self.config.eval_dt_seconds) < 1e-6:
            return list(range(full))
        seen: set[int] = set()
        indices: list[int] = []
        for k in range(active):
            raw_idx = int(round((k + 1) * dt / self.config.eval_dt_seconds)) - 1
            clamped = max(0, min(full - 1, raw_idx))
            if clamped not in seen:
                seen.add(clamped)
                indices.append(clamped)
        return indices or [0]

    def phase_name(self, epoch: int, total_epochs: int) -> str:
        """Return ``'warmup_short'``, ``'full_variable_dt'``, ``'cooldown_eval_dt'``, or ``'disabled'``."""
        return self.phase_name_for_progress(epoch / max(1, total_epochs))

    def active_frames(self, epoch: int, total_epochs: int, full_frames: int) -> int:
        """Return the number of future frames to supervise at ``epoch``."""
        return self.active_frames_for_progress(epoch / max(1, total_epochs), full_frames)

    def sample_dt(
        self,
        epoch: int,
        total_epochs: int,
        rng: random.Random | None = None,
    ) -> float:
        """Sample physical frame spacing ``dt`` (seconds) for ``epoch``."""
        return self.sample_dt_for_progress(epoch / max(1, total_epochs), rng=rng)


if "temporal_curriculum" not in SCHEDULES:
    SCHEDULES.add("temporal_curriculum", TemporalCurriculum)
