"""Built-in from-scratch decoder settings used when ``model.llm.choice`` is ``navik_decoder`` or ``navik_mot``."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Navik_VLA.core.config.sections.base import VLASection

from .moe_config import MoEConfig


class NavikDecoderConfig(VLASection):
    """Transformer, positional encoding, and optional DeepSeekMoE for HALE-WAM's built-in decoder."""

    OVERRIDES = {
        "num_layers": "dec_num_layers",
        "num_heads": "dec_num_heads",
        "mlp_dim": "dec_mlp_dim",
        "dropout": "dec_drop",
        "pos_encoding": "pos_encoding",
        "rope_theta": "rope_theta",
        "max_position_embeddings": "max_position_embeddings",
        "gradient_checkpointing": "gradient_checkpointing",
    }

    #: transformer layers, attention heads, and dense MLP width
    num_layers: int = Field(8, gt=0)
    num_heads: int = Field(16, gt=0)
    mlp_dim: int = Field(512, gt=0)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    #: rotary (rope) or learned positional table
    pos_encoding: Literal["rope", "learned"] = "rope"
    rope_theta: float = Field(10000.0, gt=0)
    #: table length (used when pos_encoding=learned)
    max_position_embeddings: int = Field(2000, gt=0)
    #: recompute transformer activations during backward pass
    gradient_checkpointing: bool = True
    #: optional DeepSeekMoE feed-forward layers
    moe: MoEConfig = Field(default_factory=MoEConfig)
