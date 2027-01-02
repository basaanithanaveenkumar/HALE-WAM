"""``model.nimbus_transformer``: weight-shared looped MoT + MoE transformer between VLM and heads."""

from __future__ import annotations

from pydantic import Field

from Navik_VLA.core.config.sections.base import VLASection


class NimbusTransformerConfig(VLASection):
    """Configuration for the looped MoT + MoE :class:`NimbusTransformer`."""

    OVERRIDES = {
        "enabled": "nimbus_transformer_enabled",
        "model_dim": "nimbus_model_dim",
        "num_loops": "nimbus_num_loops",
        "num_heads": "nimbus_num_heads",
        "num_experts": "nimbus_num_experts",
        "top_k": "nimbus_top_k",
        "expert_hidden": "nimbus_expert_hidden",
        "gate_init": "nimbus_gate_init",
        "capacity_factor": "nimbus_capacity_factor",
        "z_loss_weight": "nimbus_z_loss_weight",
        "balance_loss_weight": "nimbus_balance_loss_weight",
        "lr_scale": "nimbus_lr_scale",
        "truncate_backprop_loops": "nimbus_truncate_backprop_loops",
    }

    enabled: bool = False
    model_dim: int = Field(768, gt=0)
    num_loops: int = Field(4, ge=1)
    num_heads: int = Field(12, ge=1)
    num_experts: int = Field(8, ge=1)
    top_k: int = Field(2, ge=1)
    expert_hidden: int = Field(1920, gt=0)
    gate_init: float = Field(1e-4, ge=0.0)
    capacity_factor: float = Field(1.25, gt=0.0)
    z_loss_weight: float = Field(1e-3, ge=0.0)
    balance_loss_weight: float = Field(1e-2, ge=0.0)
    lr_scale: float = Field(0.5, gt=0.0)
    truncate_backprop_loops: int | None = Field(2, ge=1)
