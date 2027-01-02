"""Optimizer registry integration and factory for HALE-WAM training."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from typing import Any

from hale_core.registry import OPTIMIZERS, OPTIMIZERS_REGISTRY, register_optimizer
from loguru import logger
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.training.optimizers.muon_aux_adamw import (
    MuonWithAuxAdamW,
    is_lora_parameter,
    is_nimbus_parameter,
    is_pretrained_backbone_parameter,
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
        allowed = {id(p) for p in params}
        has_lora_trainable = any(
            is_lora_parameter(n) for n, p in model.named_parameters() if p.requires_grad and id(p) in allowed
        )
        has_full_ft_pretrained = any(
            is_pretrained_backbone_parameter(n) and not is_lora_parameter(n)
            for n, p in model.named_parameters()
            if p.requires_grad and id(p) in allowed
        )
        if raw_ft_lr is not None:
            finetune_lr = float(raw_ft_lr)
        elif has_full_ft_pretrained:
            finetune_lr = 0.25 * lr  # prefer conservative LR whenever full-FT pretrained weights are trainable
        elif has_lora_trainable:
            finetune_lr = 0.75 * lr  # LoRA adapters use slightly lower LR
        else:
            finetune_lr = None
        model_cfg = getattr(model, "config", None)
        raw_nimbus_scale = getattr(model_cfg, "nimbus_lr_scale", None)
        nimbus_lr_scale = 1.0 if raw_nimbus_scale is None else float(raw_nimbus_scale)  # preserve explicit 0.0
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

            extra_muon_groups: list[dict[str, Any]] = []
            extra_aux_groups: list[dict[str, Any]] = []
            nimbus_ids: set[int] = set()
            full_ft_ids: set[int] = set()
            for name, p in model.named_parameters():
                if not p.requires_grad or id(p) not in allowed:
                    continue
                if is_pretrained_backbone_parameter(name) and not is_lora_parameter(name):
                    full_ft_ids.add(id(p))
                elif is_nimbus_parameter(name):
                    nimbus_ids.add(id(p))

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

            # Route NimbusTransformer params to lr * nimbus_lr_scale (preserving explicit 0.0).
            if nimbus_ids:
                nimbus_lr = lr * nimbus_lr_scale
                nimbus_muon = [p for p in muon_params if id(p) in nimbus_ids]
                muon_params = [p for p in muon_params if id(p) not in nimbus_ids]
                nimbus_aux_d = [p for p in aux_decay if id(p) in nimbus_ids]
                aux_decay = [p for p in aux_decay if id(p) not in nimbus_ids]
                nimbus_aux_nd = [p for p in aux_no_decay if id(p) in nimbus_ids]
                aux_no_decay = [p for p in aux_no_decay if id(p) not in nimbus_ids]
                if nimbus_muon:
                    extra_muon_groups.append({"params": nimbus_muon, "lr": nimbus_lr, "weight_decay": weight_decay})
                if nimbus_aux_d:
                    extra_aux_groups.append({"params": nimbus_aux_d, "lr": nimbus_lr, "weight_decay": weight_decay})
                if nimbus_aux_nd:
                    extra_aux_groups.append({"params": nimbus_aux_nd, "lr": nimbus_lr, "weight_decay": 0.0})

            # Route full-FT pretrained weights to weight_decay=0.0 (Liu et al. 2026, App. A.1.1).
            if full_ft_ids:
                ft_lr_eff = finetune_lr if finetune_lr is not None else lr
                ft_muon_zero_wd = [p for p in muon_ft if id(p) in full_ft_ids]
                muon_ft = [p for p in muon_ft if id(p) not in full_ft_ids]
                ft_aux_zero_wd = [p for p in aux_ft_decay if id(p) in full_ft_ids]
                aux_ft_decay = [p for p in aux_ft_decay if id(p) not in full_ft_ids]
                if ft_muon_zero_wd:
                    extra_muon_groups.append({"params": ft_muon_zero_wd, "lr": ft_lr_eff, "weight_decay": 0.0})
                if ft_aux_zero_wd:
                    extra_aux_groups.append({"params": ft_aux_zero_wd, "lr": ft_lr_eff, "weight_decay": 0.0})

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
                extra_muon_groups=extra_muon_groups,
                extra_aux_groups=extra_aux_groups,
            )
            pretrained_ft_count = sum(
                p.numel() for p in (*muon_ft, *(p for g in extra_muon_groups for p in g["params"] if g["weight_decay"] == 0.0))
            )
            logger.info(
                "Optimizer: muon (lr={}, finetune_lr={}, nimbus_lr_scale={}, wd={}, momentum={}, nesterov={}, ns_steps={}, "
                "adjust_lr_fn={}, aux_fused={}, aux_foreach={}, grokfast={}, alpha={}, lamb={}) | "
                "Muon 2D params: {:,} (pretrained_ft: {:,}) | Aux AdamW params: {:,}",
                lr,
                finetune_lr if finetune_lr is not None else lr,
                nimbus_lr_scale,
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
                pretrained_ft_count,
                optimizer.aux_param_count,
            )
            return optimizer

        if finetune_lr is not None or nimbus_lr_scale != 1.0:
            allowed = {id(p) for p in params}
            decay_n, no_decay_n = [], []
            decay_nimbus, no_decay_nimbus = [], []
            decay_lora_ft, no_decay_lora_ft = [], []
            full_ft_no_decay = []
            seen: set[int] = set()
            for name, p in model.named_parameters():
                if not p.requires_grad or id(p) in seen or id(p) not in allowed:
                    continue
                seen.add(id(p))
                if is_lora_parameter(name):
                    (decay_lora_ft if p.ndim >= 2 else no_decay_lora_ft).append(p)
                elif is_pretrained_backbone_parameter(name):
                    # Pretrained full-FT weights use weight_decay=0.0 (Liu et al. 2026, App. A.1.1)
                    # so decay does not pull pretrained representations back toward zero.
                    full_ft_no_decay.append(p)
                elif is_nimbus_parameter(name):
                    (decay_nimbus if p.ndim >= 2 else no_decay_nimbus).append(p)
                elif p.ndim >= 2:
                    decay_n.append(p)
                else:
                    no_decay_n.append(p)
            for p in params:
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                (decay_n if p.ndim >= 2 else no_decay_n).append(p)
            eff_ft_lr = finetune_lr if finetune_lr is not None else lr
            nimbus_lr = lr * nimbus_lr_scale
            param_groups = [
                g
                for g in (
                    {"params": decay_n, "lr": lr, "weight_decay": weight_decay},
                    {"params": no_decay_n, "lr": lr, "weight_decay": 0.0},
                    {"params": decay_nimbus, "lr": nimbus_lr, "weight_decay": weight_decay},
                    {"params": no_decay_nimbus, "lr": nimbus_lr, "weight_decay": 0.0},
                    {"params": decay_lora_ft, "lr": eff_ft_lr, "weight_decay": weight_decay},
                    {"params": no_decay_lora_ft, "lr": eff_ft_lr, "weight_decay": 0.0},
                    {"params": full_ft_no_decay, "lr": eff_ft_lr, "weight_decay": 0.0},
                )
                if g["params"]
            ]
            fresh_count = sum(p.numel() for p in decay_n) + sum(p.numel() for p in no_decay_n)
            nimbus_count = sum(p.numel() for p in decay_nimbus) + sum(p.numel() for p in no_decay_nimbus)
            ft_count = (
                sum(p.numel() for p in decay_lora_ft)
                + sum(p.numel() for p in no_decay_lora_ft)
                + sum(p.numel() for p in full_ft_no_decay)
            )
            logger.info(
                "Optimizer groups: fresh_heads={:,} (lr={}) | nimbus={:,} (lr={}) | pretrained_ft={:,} (lr={}, full_ft_wd=0.0)",
                fresh_count,
                lr,
                nimbus_count,
                nimbus_lr,
                ft_count,
                eff_ft_lr,
            )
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

        raise NavikVLAConfigError(
            f"Unknown optimizer {choice!r}; choose one of {list(cls.SUPPORTED)}"
        )
