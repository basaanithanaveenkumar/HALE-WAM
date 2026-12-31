"""Reinforce Adjoint Matching (RAM) hyperparameters."""

from __future__ import annotations

from typing import Literal

from hale_core.config.sections.common import StrictModel
from pydantic import Field, model_validator


class RAMConfig(StrictModel):
    """Configuration for Reinforce Adjoint Matching (arXiv:2605.10759).

    Matches :class:`GRPOConfig` fields for drop-in use in VLM-rewarded simulation
    while adding flow re-noising, KL tilt temperature, and metric selection fields.
    """

    workers: int = Field(4, gt=0)
    iterations: int = Field(30, gt=0)
    prompts_per_iteration: int = Field(2, gt=0)
    group_size: int = Field(4, gt=1)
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
    checkpoint: str = "outputs/vlm_ppo/ram.pt"

    num_flow_steps: int = Field(8, gt=0)
    num_time_samples: int = Field(4, gt=0)
    init_noise_std: float = Field(0.15, ge=0.0)
    kl_beta: float = Field(1.0, gt=0.0)
    advantage_clip: float = Field(5.0, gt=0.0)
    target_mode: Literal["residual", "direct"] = "residual"
    t_min: float = Field(0.02, ge=0.0, lt=1.0)
    t_max: float = Field(0.98, gt=0.0, le=1.0)

    console_metrics: tuple[str, ...] = (
        "loss",
        "ref_mse",
        "target_norm",
        "advantage_std",
    )
    tensorboard_metrics: tuple[str, ...] = (
        "loss",
        "ref_mse",
        "target_norm",
        "advantage_std",
        "grad_norm",
        "judge_score",
        "final_lift_cm",
        "max_lift_cm",
        "success_rate",
    )

    @model_validator(mode="after")
    def _validate_time_interval(self) -> RAMConfig:
        """Ensure the flow time sampling interval is strictly non-empty."""
        if self.t_min >= self.t_max:
            raise ValueError(
                f"RAMConfig requires t_min < t_max, got t_min={self.t_min} and t_max={self.t_max}."
            )
        return self
