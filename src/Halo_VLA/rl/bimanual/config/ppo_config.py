"""PPO fine-tuning settings."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class PPOConfig(StrictModel):
    """Rollout collection and PPO updates."""

    workers: int = Field(4, gt=0)
    iterations: int = Field(60, gt=0)
    episodes_per_iteration: int = Field(32, gt=0)
    epochs: int = Field(4, gt=0)
    batch_size: int = Field(512, gt=0)
    lr: float = Field(5e-5, gt=0)
    critic_lr: float = Field(1e-3, gt=0)
    gamma: float = Field(0.99, gt=0, le=1)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    clip: float = Field(0.2, gt=0)
    max_grad_norm: float = Field(1.0, gt=0)
    #: iterations in which only the critic learns
    critic_warmup: int = Field(3, ge=0)
    save_every: int = Field(10, gt=0)
    seed: int = 0
    checkpoint: str = "outputs/bimanual/rl.pt"
