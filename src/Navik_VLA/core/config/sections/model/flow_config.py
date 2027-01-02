"""Continuous Flow Matching action decoder settings (``navik_flow`` / ``both``)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection

_BASE_FLOW_FIELDS: frozenset[str] = frozenset({
    "hidden_dim",
    "time_embed_dim",
    "num_layers",
    "num_heads",
    "mlp_ratio",
    "dropout",
    "num_ode_steps",
    "prediction",
    "sde_enabled",
    "num_trajectories",
})


class FlowConfig(VLASection):
    """ACT-style Flow-matching action decoder (Euler ODE, or stochastic SDE for RL)."""

    OVERRIDES = {
        "hidden_dim": "flow_hidden_dim",
        "time_embed_dim": "flow_time_embed_dim",
        "num_layers": "flow_num_layers",
        "num_heads": "flow_num_heads",
        "mlp_ratio": "flow_mlp_ratio",
        "dropout": "flow_dropout",
        "num_ode_steps": "flow_num_ode_steps",
        "prediction": "flow_prediction",
        "sde_enabled": "flow_sde_enabled",
        "sde_sigma": "flow_sde_sigma",
        "sde_schedule": "flow_sde_schedule",
        "num_trajectories": "flow_num_trajectories",
        "delta_actions_enabled": "delta_actions_enabled",
        "smoothness_weight": "action_smoothness_weight",
    }

    #: ACT transformer width inside velocity network
    hidden_dim: int = Field(768, gt=0)
    #: sinusoidal diffusion/flow time embedding dim
    time_embed_dim: int = Field(128, gt=0)
    #: ACT transformer decoder layers
    num_layers: int = Field(4, ge=1)
    #: attention heads inside each ACT flow block
    num_heads: int = Field(12, ge=1)
    #: FFN expansion factor inside each ACT flow block
    mlp_ratio: float = Field(4.0, gt=0.0)
    #: dropout inside ACT flow blocks
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    #: integration steps at inference
    num_ode_steps: int = Field(24, ge=1)
    #: head predicts clean action chunk ("data") or velocity field
    prediction: Literal["data", "velocity"] = "data"
    #: convert sampling ODE into stochastic SDE for RL exploration & log-probs
    sde_enabled: bool = False
    #: Gaussian SDE noise scale and decay schedule (active when sde_enabled=true)
    sde_sigma: float = Field(0.15, ge=0.0)
    sde_schedule: Literal["constant", "cosine", "linear_decay"] = "cosine"
    #: parallel trajectory samples generated per observation
    num_trajectories: int = Field(1, ge=1)
    #: opt-in: predict delta actions a_{t+k} - s_t (disabled by default)
    delta_actions_enabled: bool = False
    #: opt-in: 2nd-order chunk smoothness loss weight (disabled by default)
    smoothness_weight: float = Field(0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_sde(self) -> FlowConfig:
        # Expose sde_sigma and sde_schedule in every config so stages can toggle sde_enabled cleanly.
        return self
