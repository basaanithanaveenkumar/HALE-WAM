"""ReinFlow fine-tuning configuration (Zhang et al., NeurIPS 2025)."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class ReinFlowConfig(StrictModel):
    """Rollout collection, noise-injection network, and Clipped PPO settings for ReinFlow."""

    workers: int = Field(4, gt=0)
    iterations: int = Field(40, gt=0)
    episodes_per_iteration: int = Field(8, gt=0)
    epochs: int = Field(3, gt=0)
    batch_size: int = Field(150, gt=0)
    lr: float = Field(1e-5, gt=0)
    critic_lr: float = Field(2e-3, gt=0)
    noise_lr: float = Field(1e-4, gt=0)
    gamma: float = Field(0.99, gt=0, le=1)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    clip: float = Field(0.15, gt=0)
    target_kl: float | None = Field(0.015, gt=0)
    ent_coef: float = Field(0.001, ge=0.0)
    vf_coef: float = Field(0.5, gt=0)
    clip_vloss: bool = True
    max_grad_norm: float = Field(1.0, gt=0)
    critic_warmup: int = Field(3, ge=0)
    save_every: int = Field(10, gt=0)
    seed: int = 42
    checkpoint: str = "outputs/experiments/roboeval_reinflow/reinflow.pt"
    #: ReinFlow noise-injection bounds and initialization
    sigma_min: float = Field(0.01, gt=0)
    sigma_max: float = Field(0.5, gt=0)
    init_sigma: float = Field(0.1, gt=0)
    noise_hidden_dim: int = Field(128, gt=0)
    num_flow_steps: int = Field(8, gt=0)
    stochastic_init: bool = False
    #: Metric keys selected for console/train.log vs TensorBoard reporting
    console_metrics: list[str] = Field(
        default_factory=lambda: [
            "success_rate",
            "critic_loss",
            "approx_kl",
            "clip_fraction",
            "mean_sigma",
        ]
    )
    tensorboard_metrics: list[str] = Field(
        default_factory=lambda: [
            "judge_score",
            "final_lift",
            "max_lift",
            "success_rate",
            "critic_loss",
            "policy_loss",
            "approx_kl",
            "clip_fraction",
            "entropy",
            "mean_sigma",
        ]
    )

    @model_validator(mode="after")
    def _validate_sigma_bounds(self) -> ReinFlowConfig:
        """Ensure ``0 < sigma_min <= init_sigma <= sigma_max`` and ``sigma_min < sigma_max``."""
        if self.sigma_min >= self.sigma_max:
            raise ValueError(
                f"sigma_min ({self.sigma_min}) must be strictly less than sigma_max ({self.sigma_max})"
            )
        if not (self.sigma_min <= self.init_sigma <= self.sigma_max):
            raise ValueError(
                f"init_sigma ({self.init_sigma}) must lie within [{self.sigma_min}, {self.sigma_max}]"
            )
        return self
