"""GRPO (Group Relative Policy Optimization) hyperparameters."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class GRPOConfig(StrictModel):
    """Critic-free group-relative policy updates regularized toward the BC reference policy."""

    workers: int = Field(4, gt=0)
    iterations: int = Field(30, gt=0)
    prompts_per_iteration: int = Field(2, gt=0)
    group_size: int = Field(4, gt=2)
    epochs: int = Field(4, gt=0)
    batch_size: int = Field(128, gt=0)
    lr: float = Field(5e-5, gt=0)
    clip: float = Field(0.2, gt=0)
    kl_coef: float = Field(0.04, ge=0.0)
    ent_coef: float = Field(0.005, ge=0.0)
    target_kl: float | None = Field(0.03, gt=0)
    min_log_std: float = -4.0
    max_log_std: float = -0.5
    max_grad_norm: float = Field(1.0, gt=0)
    save_every: int = Field(10, gt=0)
    seed: int = 0
    checkpoint: str = "outputs/vlm_ppo/grpo.pt"
