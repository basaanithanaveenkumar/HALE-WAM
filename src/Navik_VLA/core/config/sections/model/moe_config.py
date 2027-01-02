"""DeepSeekMoE feed-forward settings inside ``navik_decoder`` / ``navik_mot``."""

from __future__ import annotations

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection


class MoEConfig(VLASection):
    """Sparse Mixture-of-Experts FFN for the from-scratch decoder."""

    OVERRIDES = {
        "enabled": "use_moe",
        "hid_scale": "moe_hid_scale",
        "num_routed_experts": "moe_num_routed_experts",
        "top_k": "moe_top_k",
        "num_shared_experts": "moe_num_shared_experts",
    }

    #: true uses DeepSeekMoE FFN; false uses a dense MLP FFN
    enabled: bool = True
    #: expert hidden dim multiplier vs model.latent_dim
    hid_scale: float = Field(1.2, gt=0)
    #: total routed experts per layer
    num_routed_experts: int = Field(6, ge=1)
    #: active routed experts per token
    top_k: int = Field(2, ge=1)
    #: always-active shared experts per layer
    num_shared_experts: int = Field(2, ge=0)

    @model_validator(mode="after")
    def _validate_enabled(self) -> MoEConfig:
        if not self.enabled:
            self._require_allowed_fields("moe", "enabled=false", {"enabled"})
        return self
