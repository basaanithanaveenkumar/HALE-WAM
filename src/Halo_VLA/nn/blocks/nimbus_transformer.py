"""Weight-shared looped MoT + MoE transformer bridging VLM and action/world heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from Halo_VLA.nn.blocks.nimbus_transformer_block import NimbusTransformerBlock


class NimbusTransformer(nn.Module):
    """Refines combined action, world, and vision tokens across weight-shared loops.

    Gradient stability across loops uses:
    1. Pre-RMSNorm + final RMSNorm.
    2. Tiny ``gate_init`` LayerScale residual gates inside the shared MoT+MoE block.
    3. Input re-injection ``h + x0`` on every loop iteration.
    4. Learned per-loop index embeddings.
    5. ``truncate_backprop_loops`` (default ``2``) to detach early iterations.
    """

    def __init__(
        self,
        input_dim: int = 512,
        model_dim: int = 768,
        num_loops: int = 4,
        num_heads: int = 12,
        num_experts: int = 8,
        top_k: int = 2,
        expert_hidden: int = 1920,
        gate_init: float = 1e-4,
        capacity_factor: float = 1.25,
        truncate_backprop_loops: int | None = 2,
        num_modalities: int = 3,
    ) -> None:
        super().__init__()
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if truncate_backprop_loops is not None and truncate_backprop_loops < 1:
            raise ValueError(
                f"truncate_backprop_loops must be >= 1 or None, got {truncate_backprop_loops}"
            )
        self.input_dim = int(input_dim)
        self.model_dim = int(model_dim)
        self.num_loops = int(num_loops)
        self.truncate_backprop_loops = truncate_backprop_loops

        self.in_proj = nn.Linear(input_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, input_dim)
        self.loop_embed = nn.Parameter(torch.zeros(self.num_loops, 1, model_dim))
        self.input_norm = nn.RMSNorm(model_dim)
        self.final_norm = nn.RMSNorm(model_dim)
        self.shared_block = NimbusTransformerBlock(
            model_dim=model_dim,
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=top_k,
            expert_hidden=expert_hidden,
            gate_init=gate_init,
            capacity_factor=capacity_factor,
            num_modalities=num_modalities,
        )

    def forward(
        self,
        tokens: Tensor,
        modality_ids: Tensor | None = None,
    ) -> dict[str, Tensor | list[Tensor]]:
        """Process ``(B, T, input_dim)`` through ``num_loops`` shared MoT+MoE iterations."""
        # Step 1: project tokens into the internal working width and retain x0 for re-injection.
        origin = self.in_proj(tokens)  # (B, T, D_in) -> (B, T, D_m)
        hidden = origin  # (B, T, D_m)
        total_z = tokens.new_zeros((), dtype=torch.float32)  # ()
        total_bal = tokens.new_zeros((), dtype=torch.float32)  # ()
        loop_norms: list[Tensor] = []
        detach_before = (
            max(0, self.num_loops - int(self.truncate_backprop_loops))
            if self.truncate_backprop_loops is not None
            else 0
        )

        # Step 2: loop over the shared MoT+MoE block with input re-injection and loop embeddings.
        for loop_idx in range(self.num_loops):
            loop_in = self.input_norm(hidden + origin) + self.loop_embed[loop_idx].to(hidden.dtype)  # (B, T, D_m)
            if loop_idx < detach_before:
                with torch.no_grad():
                    block_out = self.shared_block(loop_in, modality_ids=modality_ids)
                hidden = (hidden + block_out["output"]).detach()  # (B, T, D_m)
            else:
                block_out = self.shared_block(loop_in, modality_ids=modality_ids)
                hidden = hidden + block_out["output"]  # (B, T, D_m)
                total_z = total_z + block_out["z_loss"]  # ()
                total_bal = total_bal + block_out["balance_loss"]  # ()
            # Store detached 0-D tensor to avoid per-loop host-device .item() syncs.
            loop_norms.append(hidden.detach().float().norm())

        # Step 3: apply final RMSNorm and project back to input_dim.
        normed = self.final_norm(hidden)  # (B, T, D_m)
        output = self.out_proj(normed)  # (B, T, D_m) -> (B, T, D_in)
        denom = float(max(1, self.num_loops - detach_before))
        return {
            "output": output,
            "z_loss": total_z / denom,
            "balance_loss": total_bal / denom,
            "loop_norms": loop_norms,
        }
