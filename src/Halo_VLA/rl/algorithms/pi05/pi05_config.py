"""Configuration for the hierarchical pi0.5 subtask-conditioned flow policy."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class Pi05Config(StrictModel):
    """Hyperparameters for pi0.5 semantic subtask prediction and flow action expert."""

    obs_dim: int = Field(64, gt=0)
    act_dim: int = Field(16, gt=0)
    chunk_size: int = Field(16, gt=0)
    subtask_vocab_size: int = Field(32, gt=0)
    hidden_dim: int = Field(128, gt=0)
    subtask_loss_weight: float = Field(1.0, ge=0.0)
    flow_loss_weight: float = Field(1.0, ge=0.0)
    num_flow_steps: int = Field(8, gt=0)
    stop_grad_subtask_to_flow: bool = False
