"""Exponential Moving Average (EMA) shadow weights for evaluation and dual best checkpoints."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError


class ModelEMA:
    """Maintains EMA shadow copies of trainable parameters with bias-corrected warmup.

    Args:
        model: unwrapped model whose trainable parameters are tracked.
        decay: target EMA decay rate in ``[0, 1)`` (e.g. ``0.999``).
        device: optional target device for shadow & backup copies (e.g. ``"cpu"`` to save VRAM).
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        if not 0.0 <= decay < 1.0:
            raise NavikVLAConfigError(f"ema_decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.updates = 0
        self.device: torch.device | None = torch.device(device) if device is not None else None
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            copy_t = param.detach()
            if self.device is not None:
                copy_t = copy_t.to(device=self.device)  # offload shadow copy to target device
            self.shadow[name] = copy_t.clone()

    def _effective_decay(self) -> float:
        return min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA shadow weights after an optimizer step."""
        self.updates += 1
        d = self._effective_decay()
        alpha = 1.0 - d
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            shadow = self.shadow.get(name)
            if shadow is None:
                copy_t = param.detach()
                if self.device is not None:
                    copy_t = copy_t.to(device=self.device)
                self.shadow[name] = copy_t.clone()
            else:
                src = param.detach().to(device=shadow.device, dtype=shadow.dtype)
                shadow.lerp_(src, alpha)  # shadow <- d * shadow + (1 - d) * param

    @contextmanager
    def apply(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA weights into ``model`` for validation or visualization."""
        backup: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in self.shadow:
                        shadow = self.shadow[name]
                        backup[name] = param.detach().to(device=shadow.device).clone()  # store backup on shadow device
                        param.copy_(shadow.to(device=param.device, dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name].to(device=param.device, dtype=param.dtype))

    def ema_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Return a ``state_dict`` with EMA shadow parameters merged in without cloning frozen weights."""
        state: dict[str, torch.Tensor] = {}
        raw_state = model.state_dict()
        for key, tensor in raw_state.items():
            if key in self.shadow:
                shadow = self.shadow[key]
                state[key] = shadow.detach().to(dtype=tensor.dtype, copy=True)  # single-copy dtype cast
            elif self.device is not None and tensor.device != self.device:
                state[key] = tensor.detach().to(device=self.device)  # single D2H copy, no extra clone
            else:
                state[key] = tensor.detach()  # share frozen storage without duplicating VRAM
        return state

    def state_dict(self) -> dict[str, object]:
        cloned_shadow = {name: tensor.detach().clone() for name, tensor in self.shadow.items()}
        return {"decay": self.decay, "updates": self.updates, "shadow": cloned_shadow}

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        loaded_shadow = state.get("shadow", {})
        if isinstance(loaded_shadow, dict):
            for name, tensor in loaded_shadow.items():
                if name in self.shadow and torch.is_tensor(tensor):
                    self.shadow[name].copy_(tensor.to(device=self.shadow[name].device, dtype=self.shadow[name].dtype))
