"""3-phase combined Horizon Curriculum and Variable-dt temporal schedule."""

from __future__ import annotations

import random

from Halo_VLA.core.config.sections.data.temporal_curriculum_config import (
    TemporalCurriculumConfig,
)
from Halo_VLA.core.registry import SCHEDULES


class TemporalCurriculum:
    """Computes active future-frame count and frame spacing ``dt`` for each epoch."""

    def __init__(self, config: TemporalCurriculumConfig) -> None:
        self.config = config

    def phase_name(self, epoch: int, total_epochs: int) -> str:
        """Return ``'warmup_short'``, ``'full_variable_dt'``, ``'cooldown_eval_dt'``, or ``'disabled'``."""
        if not self.config.enabled:
            return "disabled"
        progress = max(0.0, min(1.0, epoch / max(1, total_epochs)))
        if progress < self.config.warmup_fraction:
            return "warmup_short"
        if progress >= 1.0 - self.config.cooldown_fraction:
            return "cooldown_eval_dt"
        return "full_variable_dt"

    def active_frames(self, epoch: int, total_epochs: int, full_frames: int) -> int:
        """Return the number of future frames to supervise at ``epoch``."""
        if not self.config.enabled or not self.config.horizon_curriculum_enabled:
            return int(full_frames)
        if self.phase_name(epoch, total_epochs) == "warmup_short":
            return min(int(full_frames), int(self.config.short_horizon_frames))
        return int(full_frames)

    def sample_dt(
        self,
        epoch: int,
        total_epochs: int,
        rng: random.Random | None = None,
    ) -> float:
        """Sample physical frame spacing ``dt`` (seconds) for ``epoch``."""
        if not self.config.enabled or not self.config.variable_dt_enabled:
            return float(self.config.eval_dt_seconds)
        phase = self.phase_name(epoch, total_epochs)
        if phase == "cooldown_eval_dt":
            return float(self.config.eval_dt_seconds)
        choices = (
            self.config.phase1_dt_choices
            if phase == "warmup_short"
            else self.config.phase2_dt_choices
        )
        chooser = rng.choice if rng is not None else random.choice
        return float(chooser(choices))


if "temporal_curriculum" not in SCHEDULES:
    SCHEDULES.add("temporal_curriculum", TemporalCurriculum)
