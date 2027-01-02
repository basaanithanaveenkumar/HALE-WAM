"""Mixture of LoRAs (MoLoRA) linear layer wrapping a frozen ``nn.Linear``."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoLoRALinear(nn.Module):
    """Wraps a frozen ``nn.Linear`` with ``K`` input-routed low-rank adapters.

    Computes ``y = W x + sum_i g_i(x) * (alpha / r) * B_i A_i x`` where router gates
    ``g(x)`` use either ``top_k`` sparse softmax or ``soft`` full softmax routing.
    Exposes per-forward Switch load-balancing loss, router z-loss, and detached expert
    usage statistics on ``last_balance_loss``, ``last_z_loss``, and ``last_expert_usage``.
    """

    def __init__(
        self,
        base: nn.Linear,
        num_experts: int = 4,
        r: int = 8,
        top_k: int = 2,
        alpha: int = 16,
        dropout: float = 0.0,
        routing: str = "top_k",
        router_temp: float = 1.0,
        router_noise: float = 0.0,
    ) -> None:
        super().__init__()
        self._validate_args(
            num_experts=num_experts,
            r=r,
            top_k=top_k,
            alpha=alpha,
            dropout=dropout,
            routing=routing,
            router_temp=router_temp,
            router_noise=router_noise,
        )
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)

        d_in = base.in_features
        d_out = base.out_features
        rank = max(1, min(r, min(d_in, d_out)))
        self.num_experts = int(num_experts)
        self.rank = rank
        self.top_k = int(top_k)
        self.routing = routing
        self.router_temp = float(router_temp)
        self.router_noise = float(router_noise)
        self.scaling = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        scale_a = 1.0 / math.sqrt(d_in)
        self.lora_a = nn.Parameter(
            torch.randn(self.num_experts, rank, d_in, device=device, dtype=dtype) * scale_a
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.num_experts, d_out, rank, device=device, dtype=dtype)
        )
        self.router = nn.Linear(d_in, self.num_experts, bias=False, device=device, dtype=dtype)

        self.last_balance_loss: torch.Tensor | None = None
        self.last_z_loss: torch.Tensor | None = None
        self.last_expert_usage: torch.Tensor | None = None

    @staticmethod
    def _validate_args(
        *,
        num_experts: int,
        r: int,
        top_k: int,
        alpha: int,
        dropout: float,
        routing: str,
        router_temp: float,
        router_noise: float,
    ) -> None:
        """Raise ``ValueError`` for invalid MoLoRA hyperparameters."""
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if r < 1:
            raise ValueError(f"r must be >= 1, got {r}")
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if routing not in ("top_k", "soft"):
            raise ValueError(f"routing must be 'top_k' or 'soft', got {routing!r}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
        if router_temp <= 0.0:
            raise ValueError(f"router_temp must be > 0, got {router_temp}")
        if router_noise < 0.0:
            raise ValueError(f"router_noise must be >= 0, got {router_noise}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

    def _route(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute input-conditioned expert gates, aux losses, and detached usage."""
        logits = self.router(x)                                        # [..., K]
        logits = logits.float() / self.router_temp                     # [..., K] fp32 stability
        if self.training and self.router_noise > 0.0:
            noise = torch.randn_like(logits) * self.router_noise       # [..., K]
            logits = logits + noise                                    # [..., K]
        log_z = torch.logsumexp(logits, dim=-1)                        # [...]
        z_loss = (log_z * log_z).mean()                                # [] router z-loss
        probs = F.softmax(logits, dim=-1)                              # [..., K]
        num_k = self.num_experts
        if self.routing == "soft":
            gates = probs.to(x.dtype)                                  # [..., K]
            load = probs.reshape(-1, num_k).mean(dim=0)                # [K]
        else:
            vals, idx = logits.topk(self.top_k, dim=-1)                # [..., k], [..., k]
            weights = F.softmax(vals, dim=-1)                          # [..., k]
            sparse = torch.zeros_like(logits)                          # [..., K]
            sparse.scatter_(-1, idx, weights)                          # [..., K]
            gates = sparse.to(x.dtype)                                 # [..., K]
            mask = torch.zeros_like(logits).scatter_(-1, idx, 1.0)     # [..., K]
            load = mask.reshape(-1, num_k).mean(dim=0) / float(self.top_k)  # [K]
        mean_prob = probs.reshape(-1, num_k).mean(dim=0)               # [K]
        balance_loss = float(num_k) * (mean_prob * load).sum()         # [] Switch load loss
        return gates, balance_loss, z_loss, load.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frozen base linear layer plus routed mixture of low-rank updates."""
        base_out = self.base(x)                                        # [..., d_out]
        gates, balance_loss, z_loss, usage = self._route(x)            # [..., K], [], [], [K]
        self.last_balance_loss = balance_loss
        self.last_z_loss = z_loss
        self.last_expert_usage = usage
        x_drop = self.drop(x)                                          # [..., d_in]
        hidden = torch.einsum("krd,...d->...kr", self.lora_a, x_drop)  # [..., K, r]
        expert_out = torch.einsum("kor,...kr->...ko", self.lora_b, hidden)  # [..., K, d_out]
        weighted = gates.unsqueeze(-1) * expert_out                    # [..., K, d_out]
        delta = weighted.sum(dim=-2) * self.scaling                    # [..., d_out]
        return base_out + delta                                        # [..., d_out]
