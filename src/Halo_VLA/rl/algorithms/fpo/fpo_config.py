"""Flow Policy Optimization (FPO) hyperparameters configured via YAML."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class FPOConfig(StrictModel):
    """Settings for sampler-agnostic FPO rollouts and CFM ELBO ratio updates."""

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
    target_kl: float | None = Field(0.03, gt=0)
    vf_coef: float = Field(0.5, gt=0)
    clip_vloss: bool = True
    max_grad_norm: float = Field(1.0, gt=0)
    critic_warmup: int = Field(3, ge=0)
    save_every: int = Field(10, gt=0)
    seed: int = 0
    checkpoint: str = "outputs/bimanual/fpo.pt"
    num_flow_steps: int = Field(8, gt=0)
    num_cfm_samples: int = Field(8, gt=0)
    init_noise_std: float = Field(1.0, gt=0)
    ratio_temperature: float = Field(1.0, gt=0)
    max_log_ratio: float = Field(10.0, gt=0)
    loss_type: Literal["mse", "huber"] = "mse"
    huber_delta: float = Field(1.0, gt=0)
    t_min: float = Field(0.02, ge=0.0, lt=1.0)
    t_max: float = Field(0.98, gt=0.0, le=1.0)
    use_recorded_noise: bool = True
    console_metrics: list[str] = Field(
        default_factory=lambda: [
            "critic_loss",
            "clip_fraction",
            "approx_kl",
            "cfm_loss_new",
            "cfm_loss_old",
            "ratio_mean",
            "ratio_std",
        ]
    )
    tensorboard_metrics: list[str] = Field(
        default_factory=lambda: [
            "judge_score",
            "final_lift_cm",
            "max_lift_cm",
            "success_rate",
            "critic_loss",
            "approx_kl",
            "clip_fraction",
            "cfm_loss_new",
            "cfm_loss_old",
            "ratio_mean",
            "ratio_std",
            "log_ratio_std",
        ]
    )

    @model_validator(mode="after")
    def _validate_time_range(self) -> FPOConfig:
        """Ensure the CFM time sampling interval ``[t_min, t_max]`` is non-empty."""
        if self.t_min >= self.t_max:
            raise ValueError(
                f"FPOConfig requires t_min < t_max, got t_min={self.t_min} and t_max={self.t_max}"
            )
        return self
