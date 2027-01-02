"""Low-Rank Adaptation (LoRA) wrapper for frozen pretrained ``nn.Linear`` layers."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen ``nn.Linear`` with trainable low-rank ``lora_a`` / ``lora_b`` adapters."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)

        rank = max(1, min(r, min(base.in_features, base.out_features)))
        self.scaling = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)  # [..., out_features]
        delta = (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scaling  # [..., out_features]
        return out + delta
