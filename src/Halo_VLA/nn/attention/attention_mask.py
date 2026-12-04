"""Which token may attend to which."""

from __future__ import annotations

import torch


def build_attention_mask(
    pad_mask: torch.Tensor | None, length: int, causal: bool, device: torch.device
) -> torch.Tensor | None:
    """Boolean mask (True = may attend) broadcastable to ``[B, H, S, S]``, or ``None``.

    Args:
        pad_mask: ``[B, S]``, 1 for real tokens.
        length: sequence length ``S``.
        causal: let position ``i`` see only positions ``<= i``.
        device: where to build the mask.
    """
    # 1. The causal triangle.
    mask = None
    if causal:
        mask = torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]  # [1, 1, S, S]
    if pad_mask is None:
        return mask
    # 2. Nobody attends to padding.
    keys = pad_mask.bool()[:, None, None, :]  # [B, 1, 1, S]
    mask = keys if mask is None else mask & keys  # [B, 1, S, S]
    # 3. Leading padding can be left with nothing to attend to, and its NaN output would spread.
    #    Only such a token may see itself.
    itself = torch.eye(length, dtype=torch.bool, device=device)[None, None]  # [1, 1, S, S]
    return mask | (itself & ~mask.any(dim=-1, keepdim=True))
