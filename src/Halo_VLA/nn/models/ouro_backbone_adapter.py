"""Adapter wrapping either a native Section 9 looped GraphModule or HF Ouro backbone."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from Halo_VLA.core.errors import ConfigSchemaError
from Halo_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Halo_VLA.core.ports.port_spec import PortSpec
from Halo_VLA.core.registry import MODELS
from Halo_VLA.nn.models.ouro_backbone import load_ouro_backbone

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
    inject_cfg: dict[str, Any] = {
        "type": injection_type,
        "inputs": {"state": "state", "input": "input"},
    }
    if injection_type in ("concat_projection", "gated_interpolation"):
        inject_cfg["model_dim"] = model_dim

    core_nodes: dict[str, Any] = {
        "inject": inject_cfg,
        "layer": {
            "type": "transformer_layer",
            "emb_dim": model_dim,
            "num_heads": num_heads,
            "mlp_dim": mlp_dim,
            "drop_fact": 0.0,
            "causal_mask": True,
            "use_moe": False,
            "norm_position": "pre",
            "norm_eps": 1e-5,
            "inputs": {"inputs": "inject.tokens", "pad_mask": "pad_mask"},
        },
    }
    core_out = "layer.tokens"
    if injection_type == "normalized_add":
        core_nodes["norm"] = {"type": "l2_norm", "inputs": {"tokens": "layer.tokens"}}
        core_out = "norm.tokens"

    return {
        "defaults": {
            "model_dim": model_dim,
            "max_seq_len": 64,
            "num_layers": 1,
            "effective_depth": loop_steps,
            "positional_encoding": {"type": "rope", "theta": rope_theta},
        },
        "blocks": {
            "dense_layer": {
                "type": "transformer_layer",
                "inputs": {
                    "inputs": {"shape": ["B", "S", "D"], "dtype": "floating"},
                    "pad_mask": {"shape": ["B", "S"], "dtype": "bool", "optional": True},
                },
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "layer_norm", "eps": 1e-5},
                    "self_attn": {
                        "type": "multi_head_attention",
                        "emb_dim": model_dim,
                        "num_heads": num_heads,
                        "causal_mask": True,
                    },
                    "ffn": {"type": "feed_forward", "mlp_dim": mlp_dim, "use_moe": False},
                },
                "outputs": {"tokens": {"shape": ["B", "S", "D"], "dtype": "floating"}},
            },
            "recurrent_core": {
                "inputs": {
                    "state": {"shape": ["B", "S", "D"], "dtype": "floating"},
                    "input": {"shape": ["B", "S", "D"], "dtype": "floating"},
                    "pad_mask": {"shape": ["B", "S"], "dtype": "bool", "optional": True},
                },
                "nodes": core_nodes,
                "outputs": {"state": {"from": core_out, "shape": ["B", "S", "D"], "dtype": "floating"}},
            },
        },
        "models": {
            "ouro_looped": {
                "inputs": {
                    "inputs": {"shape": ["B", "S", "D"], "dtype": "floating"},
                    "pad_mask": {"shape": ["B", "S"], "dtype": "bool", "optional": True},
                },
                "direct_layers": ["norm"],
                "sequence": [
                    {
                        "name": "core",
                        "type": "recurrent_core",
                        "loop": loop_steps,
                        "inputs": {"state": "inputs", "input": "inputs", "pad_mask": "pad_mask"},
                    },
                    {
                        "name": "norm",
                        "type": "layer_norm",
                        "model_dim": model_dim,
                        "inputs": {"tokens": "core.state"},
                    },
                ],
                "outputs": {"tokens": {"from": "norm.tokens", "shape": ["B", "S", "D"], "dtype": "floating"}},
            }
        },
    }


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
