"""Configuration for combined Horizon Curriculum and Variable-dt temporal augmentation."""

from __future__ import annotations

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection
from Navik_VLA.core.exceptions import NavikVLAConfigError


class TemporalCurriculumConfig(VLASection):
    """Controls the 3-phase world-model temporal training schedule.

    - **Phase 1 (warmup_short):** train on short horizons (``short_horizon_frames``)
      with smaller ``phase1_dt_choices`` so local motion stabilizes first.
    - **Phase 2 (full_variable_dt):** unlock all future frames and sample wider
      ``phase2_dt_choices`` to multiply unique training pairs 3-5x and learn
      continuous velocity physics.
    - **Phase 3 (cooldown_eval_dt):** lock ``dt = eval_dt_seconds`` (e.g. ``0.5s``
      for 2 Hz) so final checkpoints match exact evaluation/rollout timing.
    """

    #: Master switch; False preserves the fixed-horizon, fixed-fps baseline exactly.
    enabled: bool = False
    #: Gradually unlock future frames from short_horizon_frames -> full horizon.
    horizon_curriculum_enabled: bool = True
    #: Number of future frames supervised during Phase 1 warmup.
    short_horizon_frames: int = Field(2, ge=1)
    #: Fraction of total epochs spent in Phase 1 (short horizon, small dt).
    warmup_fraction: float = Field(0.30, ge=0.0, le=0.9)
    #: Fraction of total epochs spent in Phase 3 (locked eval_dt_seconds cooldown).
    cooldown_fraction: float = Field(0.10, ge=0.0, le=0.5)
    #: Randomly sample frame spacing dt from phase1/phase2 choices during training.
    variable_dt_enabled: bool = True
    #: Candidate frame spacings (seconds) sampled in Phase 1 warmup.
    phase1_dt_choices: list[float] = Field(default_factory=lambda: [0.25, 0.4, 0.5])
    #: Candidate frame spacings (seconds) sampled in Phase 2 full training.
    phase2_dt_choices: list[float] = Field(default_factory=lambda: [0.25, 0.5, 0.75])
    #: Fixed frame spacing (seconds) used in Phase 3 cooldown and evaluation.
    eval_dt_seconds: float = Field(0.5, gt=0.0)

    @model_validator(mode="after")
    def _validate_schedule(self) -> TemporalCurriculumConfig:
        if self.warmup_fraction + self.cooldown_fraction >= 1.0:
            raise NavikVLAConfigError(
                f"warmup_fraction ({self.warmup_fraction}) + cooldown_fraction ({self.cooldown_fraction}) must be < 1.0"
            )
        if not self.phase1_dt_choices or any(dt <= 0.0 for dt in self.phase1_dt_choices):
            raise NavikVLAConfigError("phase1_dt_choices must be a non-empty list of positive floats")
        if not self.phase2_dt_choices or any(dt <= 0.0 for dt in self.phase2_dt_choices):
            raise NavikVLAConfigError("phase2_dt_choices must be a non-empty list of positive floats")
        return self
