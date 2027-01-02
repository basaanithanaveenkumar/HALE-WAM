"""``model.dual_system``: single choice of System 2 / System 1 architecture (``none`` or preset)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import model_validator

from Navik_VLA.core.config.sections.base import VLASection

PRESET_NAMES = ("none", "custom", "basic", "lcb", "dp_vla", "hirt", "robodual", "dexvla", "openhelix")


class DualSystemSection(VLASection):
    """Dual-system preset (``choice``) and optional overrides for its System 1 fast policy."""

    #: dual-system preset: none | basic | lcb | dp_vla | hirt | robodual | dexvla | openhelix | custom
    choice: Literal[PRESET_NAMES] = "none"
    latent: Literal["act_token", "multi_act", "last_hidden", "pooled", "language", "middle_layer"] | None = None
    num_act_tokens: int | None = None
    multi_act_with_language: bool | None = None
    middle_layer: int | None = None
    system2_training: Literal["frozen", "prompt_tuning", "finetune"] | None = None
    policy: Literal["regression", "diffusion", "flow_matching"] | None = None
    system1_dim: int | None = None
    system1_layers: int | None = None
    system1_heads: int | None = None
    obs_resampler_tokens: int | None = None
    projector: Literal["linear", "mlp"] | None = None
    align_weight: float | None = None
    aux_weight: float | None = None
    prealign_steps: int | None = None
    async_steps: int | None = None
    system2_frame_delay: int | None = None
    lm_weight: float | None = None
    diffusion_train_steps: int | None = None
    sample_steps: int | None = None
    system1_checkpoint: str | None = None

    def options(self) -> dict[str, Any]:
        """Preset overrides given in YAML (``null`` kept: e.g. ``obs_resampler_tokens: null``)."""
        return {k: v for k, v in self.explicitly_set().items() if k != "choice"}

    @model_validator(mode="after")
    def _resolves(self) -> DualSystemSection:
        if self.choice == "none":
            self._require_allowed_fields("model.dual_system", self.choice, set())
            return self
        from Navik_VLA.dual_system.config import resolve_dual_system_config

        resolve_dual_system_config(self.choice, self.options() or None)
        return self

    def train_arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if "choice" in self.model_fields_set:
            out["dual_system"] = self.choice
        options = self.options()
        if options:
            out["dual_system_option"] = [f"{k}={'none' if v is None else v}" for k, v in options.items()]
        return out
