"""The causal text decoder: a stack of transformer blocks and a final norm."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.blocks import TransformerBlock
from Navik_VLA.nn.layers.positional import PositionalEncoding


@MODELS.register_module(name="decoder_transformer")
class DecoderTransformer(nn.Module):
    """``embeddings -> [causal block] x num_layers -> LayerNorm``.

    Args:
        num_layers: number of blocks.
        gradient_checkpointing: recompute block activations in the backward pass to save memory.

    The remaining arguments are those of :class:`~Navik_VLA.nn.blocks.TransformerBlock`.
    """

    input_ports = (
        PortSpec("inputs", ("B", "S", "D"), "floating"),
        PortSpec("pad_mask", ("B", "S"), "bool", optional=True),
    )
    output_ports = (PortSpec("tokens", ("B", "S", "D"), "floating"),)

    def __init__(
        self,
        num_layers: int = 16,
        emb_dim: int = 1024,
        num_heads: int = 32,
        mlp_dim: int = 512,
        drop_fact: float = 0.0,
        use_moe: bool = True,
        moe_hid_scale: float = 1.2,
        moe_num_routed_experts: int = 16,
        moe_top_k: int = 4,
        moe_num_shared_experts: int = 2,
        gradient_checkpointing: bool = False,
        moe_router: str = "noisy_best_k",
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    emb_dim=emb_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    drop_fact=drop_fact,
                    causal_mask=True,
                    use_moe=use_moe,
                    moe_hid_scale=moe_hid_scale,
                    moe_num_routed_experts=moe_num_routed_experts,
                    moe_top_k=moe_top_k,
                    moe_num_shared_experts=moe_num_shared_experts,
                    moe_router=moe_router,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(emb_dim)

    def forward(
        self,
        inputs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        positional: PositionalEncoding | None = None,
    ) -> torch.Tensor:
        """``inputs [B, S, D]`` -> hidden states ``[B, S, D]`` (after the final norm).

        ``positional`` is applied inside attention (RoPE rotates the queries and keys).
        """
        x = inputs  # [B, S, D]
        # Checkpointing is skipped on Apple GPUs: torch does not replay their random state, so
        # the recomputed pass would route tokens to other experts and the backward pass fails.
        recompute = self.gradient_checkpointing and self.training and x.device.type != "mps"
        # 1. The blocks, each keeping the shape.
        for layer in self.layers:
            if recompute:
                x = checkpoint(layer, x, pad_mask, positional, use_reentrant=False)  # [B, S, D]
            else:
                x = layer(x, pad_mask=pad_mask, positional=positional)  # [B, S, D]
        # 2. The final norm.
        return self.norm(x)  # [B, S, D]
