"""Optimizer registry integration and factory for HALE-WAM training."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from typing import Any

from hale_core.registry import OPTIMIZERS, OPTIMIZERS_REGISTRY, register_optimizer
from loguru import logger
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer

from Halo_VLA.core.exceptions import HaloVLAConfigError
from Halo_VLA.training.optimizers.muon_aux_adamw import (
    MuonWithAuxAdamW,
    is_lora_parameter,
    split_muon_parameters,
    split_muon_parameters_with_finetune,
)


def register_hale_wam_optimizers() -> None:
    """Register HALE-WAM's hybrid Muon optimizer in ``hale_core.registry.OPTIMIZERS``."""
    if "muon_aux_adamw" not in OPTIMIZERS_REGISTRY:
        register_optimizer("muon_aux_adamw")(MuonWithAuxAdamW)


register_hale_wam_optimizers()


class OptimizerFactory:
    """Builds a PyTorch optimizer from parsed training args / YAML config."""

    SUPPORTED = ("muon", "adamw", "adam", "sgd")

    @classmethod
    def build(
        cls,
        model: nn.Module,
        trainable_params: Iterable[nn.Parameter],
        args: argparse.Namespace | Any,
    ) -> Optimizer:
        """Instantiate the configured optimizer and log its configuration summary."""
        params = list(trainable_params)
        choice = str(getattr(args, "optimizer", "muon") or "muon").lower()
        lr = float(getattr(args, "lr", 1e-4))
        raw_ft_lr = getattr(args, "finetune_lr", None)
        if raw_ft_lr is not None:
            finetune_lr = float(raw_ft_lr)
        elif any(is_lora_parameter(n) for n, p in model.named_parameters() if p.requires_grad):
            finetune_lr = 0.75 * lr
        else:
            finetune_lr = None
        weight_decay = float(getattr(args, "weight_decay", 0.01))
        beta1 = float(getattr(args, "adam_beta1", 0.9))
        beta2 = float(getattr(args, "adam_beta2", 0.95))
        adam_eps = float(getattr(args, "adam_eps", 1e-8))

        if choice == "muon":
            momentum = float(getattr(args, "muon_momentum", 0.95))
            nesterov = bool(getattr(args, "muon_nesterov", True))
            ns_steps = int(getattr(args, "muon_ns_steps", 5))
            ns_coeffs = tuple(
                float(c)
                for c in getattr(args, "muon_ns_coefficients", (3.4445, -4.775, 2.0315))
            )
            eps = float(getattr(args, "muon_eps", 1e-7))
            adjust_lr_fn = str(getattr(args, "muon_adjust_lr_fn", "match_rms_adamw"))
            aux_fused = bool(getattr(args, "muon_aux_fused", True))
            aux_foreach = bool(getattr(args, "muon_aux_foreach", False))
            grokfast_enabled = bool(getattr(args, "muon_grokfast_enabled", False))
            grokfast_alpha = float(getattr(args, "muon_grokfast_alpha", 0.98))
            grokfast_lamb = float(getattr(args, "muon_grokfast_lamb", 2.0))

            if finetune_lr is not None:
                (
                    muon_params,
                    muon_ft,
                    aux_decay,
                    aux_no_decay,
                    aux_ft_decay,
                    aux_ft_no_decay,
                ) = split_muon_parameters_with_finetune(model, params)
            else:
                muon_params, aux_decay, aux_no_decay = split_muon_parameters(model, params)
                muon_ft, aux_ft_decay, aux_ft_no_decay = [], [], []
            optimizer = OPTIMIZERS.get("muon_aux_adamw")(
                muon_params,
                aux_decay,
                aux_no_decay,
                lr=lr,
                finetune_lr=finetune_lr,
                muon_finetune_params=muon_ft,
                aux_finetune_decay_params=aux_ft_decay,
                aux_finetune_no_decay_params=aux_ft_no_decay,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                ns_coefficients=ns_coeffs,
                eps=eps,
                adjust_lr_fn=adjust_lr_fn,
                betas=(beta1, beta2),
                adam_eps=adam_eps,
                aux_fused=aux_fused,
                aux_foreach=aux_foreach,
                grokfast_enabled=grokfast_enabled,
                grokfast_alpha=grokfast_alpha,
                grokfast_lamb=grokfast_lamb,
            )
            logger.info(
                "Optimizer: muon (lr={}, finetune_lr={}, wd={}, momentum={}, nesterov={}, ns_steps={}, "
                "adjust_lr_fn={}, aux_fused={}, aux_foreach={}, grokfast={}, alpha={}, lamb={}) | "
                "Muon 2D params: {:,} (lora: {:,}) | Aux AdamW params: {:,}",
                lr,
                finetune_lr if finetune_lr is not None else lr,
                weight_decay,
                momentum,
                nesterov,
                ns_steps,
                adjust_lr_fn,
                aux_fused,
                aux_foreach,
                grokfast_enabled,
                grokfast_alpha,
                grokfast_lamb,
                optimizer.muon_param_count,
                sum(p.numel() for p in muon_ft),
                optimizer.aux_param_count,
            )
            return optimizer

        if finetune_lr is not None:
            allowed = {id(p) for p in params}
            decay_n, no_decay_n, decay_ft, no_decay_ft = [], [], [], []
            seen: set[int] = set()
            for name, p in model.named_parameters():
                if not p.requires_grad or id(p) in seen or id(p) not in allowed:
                    continue
                seen.add(id(p))
                is_ft = is_lora_parameter(name)
                if p.ndim >= 2:
                    (decay_ft if is_ft else decay_n).append(p)
                else:
                    (no_decay_ft if is_ft else no_decay_n).append(p)
            for p in params:
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                (decay_n if p.ndim >= 2 else no_decay_n).append(p)
            param_groups = [
                g
                for g in (
                    {"params": decay_n, "lr": lr, "weight_decay": weight_decay},
                    {"params": no_decay_n, "lr": lr, "weight_decay": 0.0},
                    {"params": decay_ft, "lr": finetune_lr, "weight_decay": weight_decay},
                    {"params": no_decay_ft, "lr": finetune_lr, "weight_decay": 0.0},
                )
                if g["params"]
            ]
        else:
            decay_params = [p for p in params if p.ndim >= 2]
            no_decay_params = [p for p in params if p.ndim < 2]
            param_groups = [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ]
        if choice == "adamw":
            logger.info(
                "Optimizer: adamw (lr={}, wd={}, betas=({}, {}), eps={})",
                lr,
                weight_decay,
                beta1,
                beta2,
                adam_eps,
            )
            return AdamW(param_groups, lr=lr, betas=(beta1, beta2), eps=adam_eps)
        if choice == "adam":
            logger.info(
                "Optimizer: adam (lr={}, wd={}, betas=({}, {}), eps={})",
                lr,
                weight_decay,
                beta1,
                beta2,
                adam_eps,
            )
            return Adam(param_groups, lr=lr, betas=(beta1, beta2), eps=adam_eps)
        if choice == "sgd":
            momentum = float(getattr(args, "muon_momentum", 0.9))
            nesterov = bool(getattr(args, "muon_nesterov", True))
            logger.info(
                "Optimizer: sgd (lr={}, wd={}, momentum={}, nesterov={})",
                lr,
                weight_decay,
                momentum,
                nesterov,
            )
            return SGD(param_groups, lr=lr, momentum=momentum, nesterov=nesterov)

        raise HaloVLAConfigError(
            f"Unknown optimizer {choice!r}; choose one of {list(cls.SUPPORTED)}"
        )
