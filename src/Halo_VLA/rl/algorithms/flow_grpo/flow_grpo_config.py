"""Flow-GRPO (Fokker-Planck SDE group-relative flow RL) hyperparameters."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class FlowGRPOConfig(StrictModel):
    """Critic-free group-relative updates for flow-matching policies via SDE conversion."""

    workers: int = Field(4, gt=0)
    iterations: int = Field(30, gt=0)
    prompts_per_iteration: int = Field(2, gt=0)
    group_size: int = Field(4, gt=2)
    epochs: int = Field(4, gt=0)
    batch_size: int = Field(128, gt=0)
    lr: float = Field(5e-5, gt=0)
    clip: float = Field(0.2, gt=0)
    kl_coef: float = Field(0.04, ge=0.0)
    ent_coef: float = Field(0.0, ge=0.0)
    target_kl: float | None = Field(0.03, gt=0)
    min_log_std: float = -4.0
    max_log_std: float = -0.5
    max_grad_norm: float = Field(1.0, gt=0)
    save_every: int = Field(10, gt=0)
    seed: int = 0
    checkpoint: str = "outputs/vlm_ppo/flow_grpo.pt"
    train_steps: int = Field(4, gt=0)
    eval_steps: int = Field(12, gt=0)
    noise_level: float = Field(0.5, gt=0)
    schedule: Literal["flow_grpo", "cosine", "constant"] = "flow_grpo"
    min_std: float = Field(1e-3, gt=0)
    max_sigma: float = Field(2.0, gt=0)
    min_remaining: float = Field(1e-2, gt=0)
    min_t: float = Field(1e-2, gt=0)
    train_timestep_fraction: float = Field(1.0, gt=0, le=1.0)
    console_metrics: tuple[str, ...] = (
        "judge_score",
        "success_rate",
        "ref_kl",
        "approx_kl",
        "clip_fraction",
    )
    tensorboard_metrics: tuple[str, ...] = (
        "judge_score",
        "final_lift_cm",
        "max_lift_cm",
        "success_rate",
        "ref_kl",
        "approx_kl",
        "clip_fraction",
        "mean_step_std",
        "mean_chain_norm",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> FlowGRPOConfig:
        if self.min_std > self.max_sigma:
            raise ValueError(
                f"min_std ({self.min_std}) must be <= max_sigma ({self.max_sigma})"
            )
        if self.min_log_std > self.max_log_std:
            raise ValueError(
                f"min_log_std ({self.min_log_std}) must be <= max_log_std ({self.max_log_std})"
            )
        return self
