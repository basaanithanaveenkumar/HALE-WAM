"""MoT + MoE Transformer block with per-modality towers, joint attention, and LayerScale gates."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from Navik_VLA.nn.layers.moe_router import MoeRouter
from Navik_VLA.nn.layers.swiglu_expert import SwigluExpert


class NimbusTransformerBlock(nn.Module):
    """Shared block looped inside :class:`NimbusTransformer`.

    Combines Mixture-of-Transformers (per-modality Q/K/V/O, norms, and routers with
    joint cross-modality self-attention) and Mixture-of-Experts (top-k SwiGLU expert
    pool), modulated by LayerScale ``gate_init`` residual gates for loop stability.
    """

    def __init__(
        self,
        model_dim: int = 768,
        num_heads: int = 12,
        num_experts: int = 8,
        top_k: int = 2,
        expert_hidden: int = 1920,
        gate_init: float = 1e-4,
        capacity_factor: float = 1.25,
        num_modalities: int = 3,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError(f"model_dim ({model_dim}) must be divisible by num_heads ({num_heads})")
        if num_modalities < 1:
            raise ValueError(f"num_modalities must be >= 1, got {num_modalities}")

        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.model_dim // self.num_heads
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.num_modalities = int(num_modalities)

        # MoT per-modality attention norms and Q/K/V/O projections for 2 sub-layers.
        self.attn_norms = nn.ModuleList(
            [nn.ModuleList([nn.RMSNorm(model_dim) for _ in range(self.num_modalities)]) for _ in range(2)]
        )
        self.q_projs = nn.ModuleList(
            [nn.ModuleList([nn.Linear(model_dim, model_dim, bias=False) for _ in range(self.num_modalities)]) for _ in range(2)]
        )
        self.k_projs = nn.ModuleList(
            [nn.ModuleList([nn.Linear(model_dim, model_dim, bias=False) for _ in range(self.num_modalities)]) for _ in range(2)]
        )
        self.v_projs = nn.ModuleList(
            [nn.ModuleList([nn.Linear(model_dim, model_dim, bias=False) for _ in range(self.num_modalities)]) for _ in range(2)]
        )
        self.o_projs = nn.ModuleList(
            [nn.ModuleList([nn.Linear(model_dim, model_dim, bias=False) for _ in range(self.num_modalities)]) for _ in range(2)]
        )
        self.attn_gates = nn.ParameterList(
            [nn.Parameter(torch.full((model_dim,), float(gate_init))) for _ in range(2)]
        )

        # MoT per-modality MoE norms and routers dispatching into the shared SwiGLU expert pool.
        self.moe_norms = nn.ModuleList(
            [nn.ModuleList([nn.RMSNorm(model_dim) for _ in range(self.num_modalities)]) for _ in range(2)]
        )
        self.routers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        MoeRouter(model_dim, num_experts=num_experts, top_k=top_k, capacity_factor=capacity_factor)
                        for _ in range(self.num_modalities)
                    ]
                )
                for _ in range(2)
            ]
        )
        self.experts = nn.ModuleList(
            [nn.ModuleList([SwigluExpert(model_dim, expert_hidden) for _ in range(num_experts)]) for _ in range(2)]
        )
        self.moe_gates = nn.ParameterList(
            [nn.Parameter(torch.full((model_dim,), float(gate_init))) for _ in range(2)]
        )

    def _joint_mot_attention(self, hidden: Tensor, mod_ids: Tensor, sub_idx: int) -> Tensor:
        """Project each token with its modality tower, then run joint SDPA across all tokens."""
        batch, seq_len, dim = hidden.shape
        q = torch.zeros_like(hidden)  # (B, T, D)
        k = torch.zeros_like(hidden)  # (B, T, D)
        v = torch.zeros_like(hidden)  # (B, T, D)
        for mod in range(self.num_modalities):
            mask = mod_ids == mod  # (B, T)
            if not bool(mask.any()):
                continue
            tok = self.attn_norms[sub_idx][mod](hidden[mask])  # (M, D)
            q[mask] = self.q_projs[sub_idx][mod](tok).to(dtype=q.dtype)  # (M, D)
            k[mask] = self.k_projs[sub_idx][mod](tok).to(dtype=k.dtype)  # (M, D)
            v[mask] = self.v_projs[sub_idx][mod](tok).to(dtype=v.dtype)  # (M, D)

        q_h = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        k_h = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        v_h = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        attended = functional.scaled_dot_product_attention(q_h, k_h, v_h)  # (B, H, T, Dh)
        merged = attended.transpose(1, 2).reshape(batch, seq_len, dim)  # (B, T, D)

        out = torch.zeros_like(hidden)  # (B, T, D)
        for mod in range(self.num_modalities):
            mask = mod_ids == mod  # (B, T)
            if not bool(mask.any()):
                continue
            out[mask] = self.o_projs[sub_idx][mod](merged[mask]).to(dtype=out.dtype)  # (M, D)
        return out  # (B, T, D)

    def _apply_mot_moe(self, hidden: Tensor, mod_ids: Tensor, sub_idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """Route each modality through its own norm/router into the shared SwiGLU expert pool."""
        batch, seq_len, dim = hidden.shape
        out = torch.zeros_like(hidden)  # (B, T, D)
        z_total = hidden.new_zeros((), dtype=torch.float32)  # ()
        bal_total = hidden.new_zeros((), dtype=torch.float32)  # ()
        active_mods = 0
        for mod in range(self.num_modalities):
            mask = mod_ids == mod  # (B, T)
            if not bool(mask.any()):
                continue
            active_mods += 1
            normed = self.moe_norms[sub_idx][mod](hidden[mask])  # (M, D)
            route = self.routers[sub_idx][mod](normed.unsqueeze(0))  # weights/idx: (1, M, K)
            weights = route["weights"].squeeze(0)  # (M, K)
            indices = route["expert_index"].squeeze(0)  # (M, K)
            mod_out = torch.zeros_like(normed)  # (M, D)
            for expert_id, expert in enumerate(self.experts[sub_idx]):
                for slot in range(self.top_k):
                    sel = indices[:, slot] == expert_id  # (M,)
                    if bool(sel.any()):
                        res = expert(normed[sel]) * weights[sel, slot : slot + 1]  # (P, D)
                        mod_out[sel] = mod_out[sel] + res.to(dtype=mod_out.dtype)  # (P, D)
            out[mask] = mod_out.to(dtype=out.dtype)  # (M, D)
            z_total = z_total + route["z_loss"]  # ()
            bal_total = bal_total + route["balance_loss"]  # ()
        denom = float(max(1, active_mods))
        return out.reshape(batch, seq_len, dim), z_total / denom, bal_total / denom

    def forward(self, tokens: Tensor, modality_ids: Tensor | None = None) -> dict[str, Tensor]:
        """Run two gated MoT+MoE sub-layers over ``(B, T, model_dim)``."""
        batch, seq_len, _ = tokens.shape
        if modality_ids is None:
            mod_ids = torch.zeros((batch, seq_len), dtype=torch.long, device=tokens.device)  # [B, T]
        elif modality_ids.dim() == 1:
            mod_ids = modality_ids.unsqueeze(0).expand(batch, -1)  # [B, T]
        else:
            mod_ids = modality_ids  # [B, T]

        hidden = tokens  # [B, T, D]
        total_z = tokens.new_zeros((), dtype=torch.float32)  # []
        total_bal = tokens.new_zeros((), dtype=torch.float32)  # []
        for sub_idx in range(2):
            # Step 1: gated MoT joint cross-modality self-attention.
            attn_out = self._joint_mot_attention(hidden, mod_ids, sub_idx)  # [B, T, D]
            hidden = hidden + self.attn_gates[sub_idx].to(hidden.dtype) * attn_out  # [B, T, D]
            # Step 2: gated MoT-routed top-k MoE FFN.
            moe_out, z_loss, bal_loss = self._apply_mot_moe(hidden, mod_ids, sub_idx)  # [B, T, D]
            hidden = hidden + self.moe_gates[sub_idx].to(hidden.dtype) * moe_out  # [B, T, D]
            total_z = total_z + z_loss  # []
            total_bal = total_bal + bal_loss  # []
        return {"output": hidden, "z_loss": total_z * 0.5, "balance_loss": total_bal * 0.5}
