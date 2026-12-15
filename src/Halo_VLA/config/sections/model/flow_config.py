"""Flow-matching action decoder."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection


class FlowConfig(VLASection):
    """Flow-matching action decoder (Euler ODE or stochastic SDE for RL)."""

    OVERRIDES = {
        "hidden_dim": "flow_hidden_dim",
        "time_embed_dim": "flow_time_embed_dim",
        "num_ode_steps": "flow_num_ode_steps",
        "prediction": "flow_prediction",
        "sde_enabled": "flow_sde_enabled",
        "sde_sigma": "flow_sde_sigma",
        "sde_schedule": "flow_sde_schedule",
        "num_trajectories": "flow_num_trajectories",
    }

    hidden_dim: int = 1024
    time_embed_dim: int = 128
    num_ode_steps: int = 24
    prediction: Literal["data", "velocity"] = "data"
    sde_enabled: bool = False
    sde_sigma: float = Field(0.15, ge=0.0)
    sde_schedule: Literal["constant", "cosine", "linear_decay"] = "cosine"
    num_trajectories: int = Field(1, ge=1)
