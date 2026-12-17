"""Mixed-precision dtype and GradScaler selection for training and evaluation."""

from __future__ import annotations

import torch


def resolve_amp_dtype(precision: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Resolve ``(autocast_dtype, use_grad_scaler)`` for ``precision`` on ``device``.

    Args:
        precision: ``"auto"``, ``"bf16"``, ``"fp16"``, or ``"fp32"``.
        device: target compute device.

    Returns:
        Tuple of ``(autocast_dtype_or_none, use_grad_scaler)``. ``bf16`` preserves float32
        exponent range without GradScaler overflow, so ``"auto"`` picks ``bf16`` on MPS and
        bf16-capable CUDA GPUs, ``fp16`` + GradScaler on older CUDA, and ``fp32`` on CPU.
    """
    mode = (precision or "auto").lower()
    if mode == "fp32":
        return None, False
    if mode == "bf16":
        return torch.bfloat16, False
    if mode == "fp16":
        return torch.float16, device.type == "cuda"
    if device.type == "mps":
        return torch.bfloat16, False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    return None, False
