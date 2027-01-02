"""The routing step MoT repeats: send every token through the module of its own expert."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from Navik_VLA.nn.layers.mot.expert_assignment import EXPERTS


class PerExpert(nn.Module):
    """One copy of a module per expert, each applied only to that expert's tokens.

    Args:
        build: makes one expert's module. It must map ``[1, n, D]`` to ``[1, n, D_out]``
            without mixing tokens (a norm, a projection or a feed-forward net).
    """

    def __init__(self, build: Callable[[], nn.Module]) -> None:
        super().__init__()
        self.experts = nn.ModuleDict({name: build() for name in EXPERTS})

    def forward(self, x: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        """``x [B, S, D]``, ``owner [B, S]`` (expert index per token) -> ``[B, S, D_out]``."""
        output = None  # becomes [B, S, D_out]
        for index, name in enumerate(EXPERTS):
            # 1. The tokens this expert owns, from every sample of the batch.
            mine = owner == index  # [B, S]
            if not mine.any():
                continue
            # 2. Run the expert on just those tokens.
            result = self.experts[name](x[mine].unsqueeze(0)).squeeze(0)  # [n, D_out]
            # 3. Put the results back where the tokens came from.
            if output is None:
                output = result.new_zeros(*owner.shape, result.shape[-1])  # [B, S, D_out]
            output[mine] = result  # fills this expert's n rows
        return output  # [B, S, D_out]
