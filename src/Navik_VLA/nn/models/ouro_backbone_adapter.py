"""Adapter wrapping either a native Section 9 looped GraphModule or HF Ouro backbone."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError
from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.models.ouro_backbone import load_ouro_backbone
from Navik_VLA.nn.models.ouro_looped_spec_builder import OuroLoopedSpecBuilder

_SUPPORTED_INJECTIONS = ("normalized_add", "concat_projection", "gated_interpolation")


def _build_looped_spec(
    model_dim: int,
    num_heads: int,
    mlp_dim: int,
    loop_steps: int,
    injection_type: str,
    rope_theta: float,
) -> dict[str, Any]:
    """Build an in-memory Section 9.3 looped Ouro spec matching ``ouro_looped.yaml``."""
    return OuroLoopedSpecBuilder.build(
        model_dim=model_dim,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        loop_steps=loop_steps,
        injection_type=injection_type,
        rope_theta=rope_theta,
    )


@MODELS.register_module(name="ouro_backbone")
class OuroBackboneAdapter(nn.Module):
    """Unified interface for the looped Ouro backbone.

    Uses a native Section 9 looped ``GraphModule`` (runnable on CPU) by default,
    or delegates to HuggingFace ``load_ouro_backbone`` when ``hf_backbone_cfg`` is
    provided.
    """

    input_ports = (
        PortSpec("inputs", ("B", "S", "D"), "floating"),
        PortSpec("pad_mask", ("B", "S"), "bool", optional=True),
    )
    output_ports = (PortSpec("tokens", ("B", "S", "D"), "floating"),)

    def __init__(
        self,
        loop_config_path: str | Path | None = None,
        model_dim: int = 32,
        num_heads: int = 4,
        mlp_dim: int = 64,
        loop_steps: int = 4,
        injection_type: str = "normalized_add",
        rope_theta: float = 10000.0,
        hf_backbone_cfg: Any = None,
    ) -> None:
        """Initialize the native looped GraphModule or optional HF Ouro backbone."""
        super().__init__()
        if loop_steps < 1:
            raise ConfigSchemaError(f"OuroBackboneAdapter loop_steps must be >= 1, got {loop_steps}.")
        if model_dim <= 0:
            raise ConfigSchemaError(f"OuroBackboneAdapter model_dim must be > 0, got {model_dim}.")
        if num_heads <= 0:
            raise ConfigSchemaError(f"OuroBackboneAdapter num_heads must be > 0, got {num_heads}.")
        if model_dim % num_heads != 0:
            raise ConfigSchemaError(
                f"OuroBackboneAdapter model_dim ({model_dim}) must be divisible by num_heads ({num_heads})."
            )
        if injection_type not in _SUPPORTED_INJECTIONS:
            raise ConfigSchemaError(
                f"OuroBackboneAdapter unsupported injection_type {injection_type!r}; "
                f"expected one of {_SUPPORTED_INJECTIONS}."
            )

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.loop_steps = loop_steps
        self.injection_type = injection_type
        self.rope_theta = rope_theta

        if hf_backbone_cfg is not None:
            self.hf_backbone = load_ouro_backbone(hf_backbone_cfg)
            self.loop_graph = None
        else:
            self.hf_backbone = None
            builder = NodeGraphBuilder()
            if loop_config_path is not None:
                self.loop_graph = builder.build_model(loop_config_path, attach_hooks=False)
            else:
                spec = _build_looped_spec(
                    model_dim=model_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    loop_steps=loop_steps,
                    injection_type=injection_type,
                    rope_theta=rope_theta,
                )
                self.loop_graph = builder.build_model(spec, attach_hooks=False)

    def forward(
        self,
        inputs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run looped backbone inference over token ``inputs`` and optional ``pad_mask``."""
        if self.hf_backbone is not None:
            dtype = self.hf_backbone.embedding_parameters()[0].dtype
            attn_mask = pad_mask.to(dtype=torch.long) if pad_mask is not None else None  # [B, S]
            out = self.hf_backbone(inputs_embeds=inputs.to(dtype), attention_mask=attn_mask)
            return out.hidden_states  # [B, S, D]
        out = self.loop_graph(inputs=inputs, pad_mask=pad_mask)
        return out["tokens"]  # [B, S, D]
