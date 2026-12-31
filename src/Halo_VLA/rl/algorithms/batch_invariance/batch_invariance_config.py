"""Configuration for Paper [11] batch-invariant inference and verification."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class BatchInvarianceConfig(StrictModel):
    """Hyperparameters for batch-invariant layers and invariance verification.

    Based on He et al. (Thinking Machines Lab, 2025),
    *Defeating Nondeterminism in LLM Inference*.
    """

    tile_size: int = Field(32, ge=1)
    eps: float = Field(1e-6, gt=0.0)
    atol: float = Field(0.0, ge=0.0)
    test_batch_sizes: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16])

    @model_validator(mode="after")
    def _validate_batch_sizes(self) -> BatchInvarianceConfig:
        """Ensure ``test_batch_sizes`` is non-empty and contains only positive integers."""
        if not self.test_batch_sizes:
            raise ValueError("BatchInvarianceConfig requires non-empty test_batch_sizes")
        for size in self.test_batch_sizes:
            if size < 1:
                raise ValueError(
                    f"BatchInvarianceConfig test_batch_sizes entries must be >= 1, got {size}"
                )
        return self
