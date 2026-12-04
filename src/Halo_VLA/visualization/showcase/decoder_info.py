"""Which decoder a model uses, as far as the diagram needs to know."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderInfo:
    """The numbers and names printed in the middle block.

    Args:
        kind: ``"single"`` (built-in causal decoder), ``"mot"`` or ``"llm"``.
        name: the pretrained backbone, for ``"llm"``.
        layers: decoder layers.
        mixture_of_experts: the built-in feed-forward nets are mixtures of experts.
        action_steps: Euler steps of the action head.
    """

    kind: str = "single"
    name: str = ""
    layers: int = 8
    mixture_of_experts: bool = True
    action_steps: int = 24

    @classmethod
    def from_config(cls, config) -> "DecoderInfo":
        """Read it from a ``HaloVLMConfig``."""
        llm = getattr(config, "llm_backbone", None)
        kind = "llm" if llm else "mot" if getattr(config, "use_mot", False) else "single"
        return cls(
            kind=kind,
            name=str(llm or ""),
            layers=config.dec_num_layers,
            mixture_of_experts=config.use_moe,
            action_steps=config.flow_num_ode_steps,
        )

    @property
    def title(self) -> str:
        """Heading of the decoder block."""
        return {"single": "MULTIMODAL TRANSFORMER", "mot": "MIXTURE OF TRANSFORMERS", "llm": "MULTIMODAL LLM"}[self.kind]

    @property
    def detail(self) -> str:
        """Line under the heading."""
        if self.kind == "mot":
            return f"{self.layers} layers  ·  3 experts, 1 causal attention"
        if self.kind == "llm":
            return f"decoder: {self.name}"
        forward = "MoE" if self.mixture_of_experts else "dense"
        return f"{self.layers} layers  ·  causal, RoPE, {forward}"
