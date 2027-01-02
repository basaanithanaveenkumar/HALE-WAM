"""MoLoRA adapter injector, auxiliary loss collector, and expert usage monitor."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from loguru import logger

from Navik_VLA.nn.layers.lora_linear import LoRALinear
from Navik_VLA.nn.layers.molora_linear import MoLoRALinear
from Navik_VLA.nn.models.lora_targets import _EXCLUDED_LINEAR_LEAVES


class MoLoRAAdapter:
    """Freezes base weights and wraps selected ``nn.Linear`` layers with ``MoLoRALinear``."""

    @classmethod
    def _wrap_children(
        cls,
        module: nn.Module,
        target_set: set[str] | None,
        kwargs: dict,
    ) -> int:
        """Recursively wrap matching ``nn.Linear`` children in-place."""
        wrapped = 0
        for name, child in list(module.named_children()):
            # Skip nn.MultiheadAttention.out_proj because F.multi_head_attention_forward reads .weight directly.
            if isinstance(module, nn.MultiheadAttention) and name == "out_proj":
                continue
            if isinstance(child, (MoLoRALinear, LoRALinear)):
                continue
            if isinstance(child, nn.Linear):
                if target_set is None and name in _EXCLUDED_LINEAR_LEAVES:
                    continue
                if target_set is not None and name not in target_set:
                    continue
                setattr(module, name, MoLoRALinear(child, **kwargs))
                wrapped += 1
            else:
                wrapped += cls._wrap_children(child, target_set, kwargs)
        return wrapped

    @classmethod
    def apply(
        cls,
        module: nn.Module,
        *,
        target_modules: Sequence[str] | None = None,
        num_experts: int = 4,
        r: int = 8,
        top_k: int = 2,
        alpha: int = 16,
        dropout: float = 0.0,
        routing: str = "top_k",
        router_temp: float = 1.0,
        router_noise: float = 0.0,
    ) -> int:
        """Freeze ``module`` and replace target ``nn.Linear`` layers with ``MoLoRALinear``.

        Returns:
            Number of linear layers wrapped.
        """
        for param in module.parameters():
            param.requires_grad_(False)
        target_set = set(target_modules) if target_modules is not None else None
        kwargs = {
            "num_experts": num_experts,
            "r": r,
            "top_k": top_k,
            "alpha": alpha,
            "dropout": dropout,
            "routing": routing,
            "router_temp": router_temp,
            "router_noise": router_noise,
        }
        wrapped = cls._wrap_children(module, target_set, kwargs)
        logger.info(
            "MoLoRAAdapter: wrapped {} linear layers (K={}, r={}, k={}, routing={})",
            wrapped,
            num_experts,
            r,
            top_k,
            routing,
        )
        return wrapped

    @classmethod
    def collect_aux_losses(
        cls, model: nn.Module
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return mean ``(balance_loss, z_loss)`` across active ``MoLoRALinear`` layers."""
        bal_losses: list[torch.Tensor] = []
        z_losses: list[torch.Tensor] = []
        for mod in model.modules():
            if not isinstance(mod, MoLoRALinear):
                continue
            if mod.last_balance_loss is not None:
                bal_losses.append(mod.last_balance_loss)
            if mod.last_z_loss is not None:
                z_losses.append(mod.last_z_loss)
        bal_mean = torch.stack(bal_losses).mean() if bal_losses else None
        z_mean = torch.stack(z_losses).mean() if z_losses else None
        return bal_mean, z_mean

    @classmethod
    def expert_usage_summary(cls, model: nn.Module) -> dict[str, list[float]]:
        """Return detached mean expert load fractions for each ``MoLoRALinear`` layer."""
        summary: dict[str, list[float]] = {}
        for name, mod in model.named_modules():
            if isinstance(mod, MoLoRALinear) and mod.last_expert_usage is not None:
                summary[name] = [float(v) for v in mod.last_expert_usage.tolist()]
        return summary
