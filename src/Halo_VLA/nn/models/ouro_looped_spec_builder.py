"""In-memory Section 9.3 looped Ouro specification builder."""

from __future__ import annotations

from typing import Any


class OuroLoopedSpecBuilder:
    """Builds a Section 9.3 looped Ouro YAML-equivalent dict for ``NodeGraphBuilder``."""

    @staticmethod
    def build(
        *,
        model_dim: int,
        num_heads: int,
        mlp_dim: int,
        loop_steps: int,
        injection_type: str,
        rope_theta: float,
    ) -> dict[str, Any]:
        """Return an in-memory Section 9.3 looped Ouro spec matching ``ouro_looped.yaml``."""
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
                    "outputs": {
                        "state": {"from": core_out, "shape": ["B", "S", "D"], "dtype": "floating"}
                    },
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
                    "outputs": {
                        "tokens": {"from": "norm.tokens", "shape": ["B", "S", "D"], "dtype": "floating"}
                    },
                }
            },
        }
