"""One pre-norm transformer block: attention, then a dense or mixture-of-experts feed-forward net."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.errors import ConfigSchemaError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.blocks.feed_forward import FeedForward
from Navik_VLA.nn.blocks.moe.deepseek_moe import DeepseekMoE
from Navik_VLA.nn.layers.attention.multi_head_attention import MultiHeadAttn
from Navik_VLA.nn.layers.positional import PositionalEncoding


@BLOCKS.register_module(name="transformer_block")
class TransformerBlock(nn.Module):
    """Attention and feed-forward, each with a norm before or after it and a residual connection.

    Args:
        emb_dim: token width.
        num_heads: attention heads.
        mlp_dim: hidden width of the dense feed-forward net (``use_moe=False``).
        drop_fact: dropout.
        causal_mask: causal self-attention.
        use_moe: use :class:`~Navik_VLA.nn.moe.DeepseekMoE` as the feed-forward net.
        moe_hid_scale: expert hidden width is ``round(emb_dim * moe_hid_scale)``.
        moe_num_routed_experts: experts the router chooses from.
        moe_top_k: routed experts per token.
        moe_num_shared_experts: experts every token uses.
        moe_router: router name in :data:`~Navik_VLA.nn.moe.ROUTERS`.
        norm_position: ``"pre"`` (default, matches legacy checkpoints) or ``"post"``.
        norm_eps: epsilon passed to both ``nn.LayerNorm`` layers.
    """

    input_ports = (
        PortSpec("inputs", ("B", "S", "D"), "floating"),
        PortSpec("pad_mask", ("B", "S"), "bool", optional=True),
    )
    output_ports = (PortSpec("tokens", ("B", "S", "D"), "floating"),)

    def __init__(
        self,
        emb_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 512,
        drop_fact: float = 0.0,
        causal_mask: bool = False,
        use_moe: bool = True,
        moe_hid_scale: float = 1.2,
        moe_num_routed_experts: int = 16,
        moe_top_k: int = 4,
        moe_num_shared_experts: int = 2,
        moe_router: str = "noisy_best_k",
        norm_position: str = "pre",
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if norm_position not in ("pre", "post"):
            raise ConfigSchemaError(
                f"TransformerBlock norm_position must be 'pre' or 'post', got {norm_position!r}."
            )
        self.norm_position = norm_position
        self.attn = MultiHeadAttn(emb_dim, num_heads, drop_fact, causal_mask)
        self.norm1 = nn.LayerNorm(emb_dim, eps=norm_eps)
        self.use_moe = use_moe
        if use_moe:
            self.ffn = DeepseekMoE(
                emb_dim,
                round(emb_dim * moe_hid_scale),
                num_routed_experts=moe_num_routed_experts,
                best_k=moe_top_k,
                num_shared_experts=moe_num_shared_experts,
                router=moe_router,
            )
        else:
            self.ffn = FeedForward(emb_dim, mlp_dim, drop_fact)
        self.norm2 = nn.LayerNorm(emb_dim, eps=norm_eps)

    def forward(
        self,
        inputs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        positional: PositionalEncoding | None = None,
    ) -> torch.Tensor:
        """``inputs [B, S, D]`` -> ``[B, S, D]``; ``pad_mask [B, S]`` is 1 for real tokens."""
        if self.norm_position == "post":
            x = self.norm1(inputs + self.attn(inputs, pad_mask=pad_mask, positional=positional))  # [B, S, D]
            return self.norm2(x + self.ffn(x))  # [B, S, D]
        # 1. Attention block, with a residual connection.
        x = inputs + self.attn(self.norm1(inputs), pad_mask=pad_mask, positional=positional)  # [B, S, D]
        # 2. Feed-forward block, with a residual connection.
        return x + self.ffn(self.norm2(x))  # [B, S, D]


if "transformer_layer" not in BLOCKS:
    BLOCKS.add("transformer_layer", TransformerBlock)
