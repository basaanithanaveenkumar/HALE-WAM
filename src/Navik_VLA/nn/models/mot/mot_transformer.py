"""The MoT decoder: a stack of MoT blocks that can replace the built-in causal decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from Navik_VLA.nn.blocks.feed_forward import FeedForward
from Navik_VLA.nn.blocks.moe.deepseek_moe import DeepseekMoE
from Navik_VLA.nn.blocks.mot.mot_block import MoTBlock
from Navik_VLA.nn.layers.mot.per_expert import PerExpert
from Navik_VLA.nn.layers.positional import PositionalEncoding


class MoTTransformer(nn.Module):
    """``embeddings -> [MoT block] x num_layers -> per-expert LayerNorm``.

    The algorithm, per forward pass:

    1. Every token is assigned to one expert (see ``ExpertAssignment``).
    2. In every layer, each expert normalises its tokens and projects them to queries, keys
       and values with its own weights.
    3. One causal attention runs over all tokens together.
    4. Each expert projects the attention result of its tokens and runs its feed-forward net.
    5. After the last layer each expert applies its final norm.

    Tokens never change place, so everything that reads positions of the sequence (the language
    head, the action head, the frame predictor) works as with the single decoder.

    Args:
        num_layers: number of blocks.
        emb_dim: token width, shared by the experts.
        num_heads: attention heads.
        mlp_dim: hidden width of the dense feed-forward nets (``use_moe=False``).
        drop_fact: dropout.
        use_moe: give every expert a mixture-of-experts feed-forward net instead of a dense one.
        moe_hid_scale, moe_num_routed_experts, moe_top_k, moe_num_shared_experts, moe_router:
            settings of that feed-forward net.
        gradient_checkpointing: recompute block activations in the backward pass to save memory.
    """

    def __init__(
        self,
        num_layers: int = 8,
        emb_dim: int = 512,
        num_heads: int = 16,
        mlp_dim: int = 512,
        drop_fact: float = 0.0,
        use_moe: bool = True,
        moe_hid_scale: float = 1.2,
        moe_num_routed_experts: int = 6,
        moe_top_k: int = 2,
        moe_num_shared_experts: int = 2,
        moe_router: str = "noisy_best_k",
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing

        def build_feed_forward() -> nn.Module:
            if not use_moe:
                return FeedForward(emb_dim, mlp_dim, drop_fact)
            return DeepseekMoE(
                emb_dim,
                round(emb_dim * moe_hid_scale),
                num_routed_experts=moe_num_routed_experts,
                best_k=moe_top_k,
                num_shared_experts=moe_num_shared_experts,
                router=moe_router,
            )

        self.layers = nn.ModuleList(
            [MoTBlock(emb_dim, num_heads, build_feed_forward, drop_fact) for _ in range(num_layers)]
        )
        self.norm = PerExpert(lambda: nn.LayerNorm(emb_dim))

    def forward(
        self,
        inputs: torch.Tensor,
        owner: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        positional: PositionalEncoding | None = None,
    ) -> torch.Tensor:
        """``inputs [B, S, D]``, ``owner [B, S]`` (expert per token) -> hidden states ``[B, S, D]``."""
        x = inputs  # [B, S, D]
        # Checkpointing is skipped on Apple GPUs for the same reason as in the single decoder.
        recompute = self.gradient_checkpointing and self.training and x.device.type != "mps"
        # 1. The blocks, each keeping the shape.
        for layer in self.layers:
            if recompute:
                x = checkpoint(layer, x, owner, pad_mask, positional, use_reentrant=False)  # [B, S, D]
            else:
                x = layer(x, owner, pad_mask, positional)  # [B, S, D]
        # 2. The final norm of each expert.
        return self.norm(x, owner)  # [B, S, D]
