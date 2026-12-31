"""Configuration schema for Truncated Importance Sampling (TIS) mismatch correction."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class TISConfig(StrictModel):
    """Hyperparameters for TIS weighting and train-inference mismatch diagnostics.

    Follows Zhong et al., *Diagnosing Training-Inference Mismatch in LLM RL*.
    """

    truncation_cap: float = Field(2.0, ge=1.0)
    lower_cap: float = Field(0.5, gt=0.0, le=1.0)
    two_sided: bool = False
    seq_rejection_ratio: float = Field(4.0, gt=1.0)
    kl_alert_threshold: float = Field(0.05, gt=0.0)
    max_log_ratio: float = Field(20.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_caps(self) -> TISConfig:
        """Validate truncation cap ordering and bounds."""
        if self.truncation_cap < 1.0:
            raise ValueError(f"truncation_cap must be >= 1.0, got {self.truncation_cap}")
        if not 0.0 < self.lower_cap <= 1.0:
            raise ValueError(f"lower_cap must be in (0, 1], got {self.lower_cap}")
        if self.lower_cap > self.truncation_cap:
            raise ValueError(
                f"lower_cap ({self.lower_cap}) must be <= truncation_cap ({self.truncation_cap})"
            )
        return self
