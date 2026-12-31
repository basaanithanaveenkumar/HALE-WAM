"""Real-Time Chunking (RTC) configuration schema."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class RTCConfig(StrictModel):
    """Hyperparameters for Training-Time and Inference-Time Real-Time Chunking.

    Implements settings from Black, Ren, Equi, and Levine (2025):
    *Training-Time Action Conditioning for Efficient Real-Time Chunking*.
    """

    chunk_size: int = Field(16, gt=0)
    min_prefix_steps: int = Field(0, ge=0)
    max_prefix_steps: int = Field(6, ge=0)
    prefix_dropout: float = Field(0.1, ge=0.0, le=1.0)
    soft_mask_decay: float = Field(1.0, gt=0.0)
    guidance_weight: float = Field(0.5, ge=0.0)
    num_flow_steps: int = Field(8, gt=0)
    mode: Literal["training_time", "inference_inpaint"] = "training_time"

    @model_validator(mode="after")
    def _validate_prefix_bounds(self) -> RTCConfig:
        """Ensure ``0 <= min_prefix_steps <= max_prefix_steps < chunk_size``."""
        if self.min_prefix_steps > self.max_prefix_steps:
            raise ValueError(
                f"RTCConfig requires min_prefix_steps <= max_prefix_steps, "
                f"got {self.min_prefix_steps} > {self.max_prefix_steps}."
            )
        if self.max_prefix_steps >= self.chunk_size:
            raise ValueError(
                f"RTCConfig requires max_prefix_steps < chunk_size, "
                f"got max_prefix_steps={self.max_prefix_steps} >= chunk_size={self.chunk_size}."
            )
        return self
