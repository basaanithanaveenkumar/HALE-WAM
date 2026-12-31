"""Configuration schema for Causal Confusion in Imitation Learning."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class CausalILConfig(StrictModel):
    """Hyperparameters for causal graph mask regularization and intervention probing.

    Implements the settings from de Haan, Jayaraman & Levine (NeurIPS 2019),
    *Causal Confusion in Imitation Learning*.
    """

    obs_dim: int = Field(8, gt=0)
    history_dropout_prob: float = Field(0.5, ge=0.0, le=1.0)
    mask_prob: float = Field(0.5, ge=0.0, le=1.0)
    intervention_weight: float = Field(1.0, ge=0.0)
    num_candidate_graphs: int = Field(4, gt=0)
    spurious_indices: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_spurious_indices(self) -> CausalILConfig:
        """Verify every spurious feature index lies within ``[0, obs_dim)``."""
        for idx in self.spurious_indices:
            if idx < 0 or idx >= self.obs_dim:
                raise ValueError(
                    f"spurious_indices entry {idx} is out of bounds for obs_dim={self.obs_dim}"
                )
        if len(set(self.spurious_indices)) != len(self.spurious_indices):
            raise ValueError("spurious_indices must not contain duplicate indices")
        return self
