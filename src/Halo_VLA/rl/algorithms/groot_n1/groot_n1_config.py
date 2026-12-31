"""Configuration for the dual-system GR00T N1 cross-embodiment flow policy."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


def _default_embodiment_dims() -> dict[str, tuple[int, int]]:
    """Return default ``(state_dim, act_dim)`` pairs for supported embodiments."""
    return {
        "bimanual_panda": (33, 16),
        "aloha": (14, 14),
        "g1": (29, 29),
    }


class GrootN1Config(StrictModel):
    """Hyperparameters for System-2 VLM conditioning and System-1 Flow DiT."""

    vlm_dim: int = Field(64, gt=0)
    hidden_dim: int = Field(128, gt=0)
    chunk_size: int = Field(16, gt=0)
    num_layers: int = Field(2, gt=0)
    num_heads: int = Field(4, gt=0)
    num_flow_steps: int = Field(8, gt=0)
    embodiment_dims: dict[str, tuple[int, int]] = Field(default_factory=_default_embodiment_dims)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> GrootN1Config:
        """Ensure attention heads divide hidden dim and embodiment dims are positive."""
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if not self.embodiment_dims:
            raise ValueError("embodiment_dims must contain at least one embodiment")
        for name, (state_dim, act_dim) in self.embodiment_dims.items():
            if state_dim <= 0 or act_dim <= 0:
                raise ValueError(
                    f"Embodiment '{name}' dimensions must be > 0, got {(state_dim, act_dim)}"
                )
        return self
