"""Hybrid Muon + auxiliary AdamW optimizer for transformer/VLA models.

``torch.optim.Muon`` orthogonalizes 2D gradient matrices via Newton-Schulz iterations and
strictly requires ``param.ndim == 2``. This wrapper routes 2D hidden weight matrices (excluding
embeddings and language-model heads) to :class:`torch.optim.Muon` and all remaining trainable
parameters (embeddings, LM heads, 1D norms/biases, 3D/4D conv and positional tensors) to
:class:`torch.optim.AdamW`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW, Optimizer

_EXCLUDED_MUON_NAME_FRAGMENTS = (
    "embed",
    "wte",
    "wpe",
    "lm_head",
    "pos_embed",
    "plane_type_embeddings",
    "token_type",
)


def is_lora_parameter(name: str) -> bool:
    """Return True when ``name`` belongs to a LoRA adapter parameter."""
    return "lora_" in name.lower()


def is_pretrained_backbone_parameter(name: str) -> bool:
    """Return True when ``name`` belongs to a pretrained VLM/LLM backbone or LoRA adapter."""
    if is_lora_parameter(name):
        return True
    if name.startswith(("vlm.", "language.")):
        return True
    return ".vlm." in name or ".language." in name


def is_nimbus_parameter(name: str) -> bool:
    """Return True when ``name`` belongs to the looped NimbusTransformer bridge."""
    return name.startswith("nimbus_transformer.") or ".nimbus_transformer." in name


def _is_muon_parameter(name: str, param: nn.Parameter) -> bool:
    """Return True when ``param`` is a 2D hidden weight matrix suited for Muon."""
    if param.ndim != 2:
        return False
    lower = name.lower()
    return not any(fragment in lower for fragment in _EXCLUDED_MUON_NAME_FRAGMENTS)


def split_muon_parameters_with_finetune(
    module: nn.Module,
    trainable_params: Iterable[nn.Parameter] | None = None,
) -> tuple[
    list[nn.Parameter],
    list[nn.Parameter],
    list[nn.Parameter],
    list[nn.Parameter],
    list[nn.Parameter],
    list[nn.Parameter],
]:
    """Partition trainable parameters into normal and pretrained/LoRA-finetune Muon / Aux AdamW groups.

    Returns:
        ``(muon_normal, muon_finetune, aux_decay_normal, aux_no_decay_normal,
        aux_decay_finetune, aux_no_decay_finetune)``.
    """
    allowed = {id(p) for p in trainable_params} if trainable_params is not None else None
    muon_normal: list[nn.Parameter] = []
    muon_finetune: list[nn.Parameter] = []
    aux_decay_normal: list[nn.Parameter] = []
    aux_no_decay_normal: list[nn.Parameter] = []
    aux_decay_finetune: list[nn.Parameter] = []
    aux_no_decay_finetune: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen or (allowed is not None and pid not in allowed):
            continue
        seen.add(pid)
        is_ft = is_pretrained_backbone_parameter(name)  # route both LoRA and full-FT pretrained weights
        if _is_muon_parameter(name, param):
            (muon_finetune if is_ft else muon_normal).append(param)
        elif param.ndim >= 2:
            (aux_decay_finetune if is_ft else aux_decay_normal).append(param)
        else:
            (aux_no_decay_finetune if is_ft else aux_no_decay_normal).append(param)

    if trainable_params is not None:
        for param in trainable_params:
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim == 2:
                muon_normal.append(param)
            elif param.ndim >= 2:
                aux_decay_normal.append(param)
            else:
                aux_no_decay_normal.append(param)

    return (
        muon_normal,
        muon_finetune,
        aux_decay_normal,
        aux_no_decay_normal,
        aux_decay_finetune,
        aux_no_decay_finetune,
    )


def split_muon_parameters(
    module: nn.Module,
    trainable_params: Iterable[nn.Parameter] | None = None,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Partition trainable parameters into ``(muon_2d, aux_decay, aux_no_decay)``."""
    allowed = {id(p) for p in trainable_params} if trainable_params is not None else None
    muon_params: list[nn.Parameter] = []
    aux_decay: list[nn.Parameter] = []
    aux_no_decay: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen or (allowed is not None and pid not in allowed):
            continue
        seen.add(pid)
        if _is_muon_parameter(name, param):
            muon_params.append(param)
        elif param.ndim >= 2:
            aux_decay.append(param)
        else:
            aux_no_decay.append(param)

    # Catch any trainable parameters passed explicitly that were not yielded by named_parameters.
    if trainable_params is not None:
        for param in trainable_params:
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim == 2:
                muon_params.append(param)
            elif param.ndim >= 2:
                aux_decay.append(param)
            else:
                aux_no_decay.append(param)

    return muon_params, aux_decay, aux_no_decay


class MuonWithAuxAdamW(Optimizer):
    """Single ``torch.optim.Optimizer`` combining ``torch.optim.Muon`` and auxiliary ``AdamW``.

    Exposes the exact underlying ``param_groups`` list by reference so standard PyTorch
    schedulers (e.g. ``CosineAnnealingLR``) and ``GradScaler`` work transparently.

    Args:
        muon_params: 2D hidden matrix parameters optimized by Muon.
        aux_decay_params: non-Muon parameters with ``ndim >= 2`` (AdamW with weight decay).
        aux_no_decay_params: parameters with ``ndim < 2`` (AdamW with zero weight decay).
        lr: peak learning rate shared across groups (Muon uses ``adjust_lr_fn`` scaling).
        weight_decay: weight decay for Muon and ``aux_decay_params``.
        momentum: Muon momentum coefficient.
        nesterov: enable Nesterov momentum inside Muon.
        ns_steps: Newton-Schulz orthogonalization iterations per step.
        ns_coefficients: quintic Newton-Schulz coefficients ``(a, b, c)``.
        eps: numerical epsilon inside Muon.
        adjust_lr_fn: PyTorch Muon LR scaling rule (``"match_rms_adamw"`` recommended).
        betas: AdamW ``(beta1, beta2)`` for auxiliary parameters.
        adam_eps: AdamW epsilon for auxiliary parameters.
    """

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        aux_decay_params: list[nn.Parameter],
        aux_no_decay_params: list[nn.Parameter],
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
        eps: float = 1e-7,
        adjust_lr_fn: str = "match_rms_adamw",
        betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        aux_fused: bool = True,
        aux_foreach: bool = False,
        grokfast_enabled: bool = False,
        grokfast_alpha: float = 0.98,
        grokfast_lamb: float = 2.0,
        finetune_lr: float | None = None,
        muon_finetune_params: list[nn.Parameter] | None = None,
        aux_finetune_decay_params: list[nn.Parameter] | None = None,
        aux_finetune_no_decay_params: list[nn.Parameter] | None = None,
        extra_muon_groups: list[dict[str, Any]] | None = None,
        extra_aux_groups: list[dict[str, Any]] | None = None,
    ) -> None:
        muon_cls = getattr(torch.optim, "Muon", None)
        if muon_cls is None:
            raise RuntimeError("torch.optim.Muon is not available in this PyTorch build")

        ft_lr = float(finetune_lr) if finetune_lr is not None else float(lr)
        muon_ft = list(muon_finetune_params or [])
        aux_ft_decay = list(aux_finetune_decay_params or [])
        aux_ft_no_decay = list(aux_finetune_no_decay_params or [])

        self.defaults: dict[str, Any] = {
            "lr": lr,
            "finetune_lr": ft_lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "ns_coefficients": tuple(ns_coefficients),
            "eps": eps,
            "adjust_lr_fn": adjust_lr_fn,
            "betas": tuple(betas),
            "adam_eps": adam_eps,
            "grokfast_enabled": bool(grokfast_enabled),
            "grokfast_alpha": float(grokfast_alpha),
            "grokfast_lamb": float(grokfast_lamb),
        }
        self._grokfast_enabled = bool(grokfast_enabled)
        self._grokfast_alpha = float(grokfast_alpha)
        self._grokfast_lamb = float(grokfast_lamb)
        self._grokfast_ema: dict[int, torch.Tensor] = {}
        self._muon: Optimizer | None = None
        muon_groups: list[dict[str, Any]] = []
        if muon_params:
            muon_groups.append({"params": muon_params, "lr": lr, "weight_decay": weight_decay})
        if muon_ft:
            muon_groups.append({"params": muon_ft, "lr": ft_lr, "weight_decay": weight_decay})
        for grp in (extra_muon_groups or ()):
            if grp.get("params"):
                muon_groups.append(grp)
        if muon_groups:
            self._muon = muon_cls(
                muon_groups,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=nesterov,
                ns_coefficients=tuple(ns_coefficients),
                eps=eps,
                ns_steps=ns_steps,
                adjust_lr_fn=adjust_lr_fn,
            )

        aux_groups: list[dict[str, Any]] = []
        if aux_decay_params:
            aux_groups.append({"params": aux_decay_params, "lr": lr, "weight_decay": weight_decay})
        if aux_no_decay_params:
            aux_groups.append({"params": aux_no_decay_params, "lr": lr, "weight_decay": 0.0})
        if aux_ft_decay:
            aux_groups.append({"params": aux_ft_decay, "lr": ft_lr, "weight_decay": weight_decay})
        if aux_ft_no_decay:
            aux_groups.append({"params": aux_ft_no_decay, "lr": ft_lr, "weight_decay": 0.0})
        for grp in (extra_aux_groups or ()):
            if grp.get("params"):
                aux_groups.append(grp)
        all_aux = [p for g in aux_groups for p in g["params"]]
        can_use_fused = (
            aux_fused
            and bool(all_aux)
            and all(p.is_cuda and p.is_floating_point() for p in all_aux)
        )
        adamw_kwargs: dict[str, Any] = {"lr": lr, "betas": betas, "eps": adam_eps}
        if can_use_fused:
            adamw_kwargs["fused"] = True
        else:
            adamw_kwargs["foreach"] = bool(aux_foreach)
        self._aux: Optimizer | None = AdamW(aux_groups, **adamw_kwargs) if aux_groups else None

        # Share the exact param_group dict objects so LR schedulers update both optimizers.
        self.param_groups = (
            (self._muon.param_groups if self._muon is not None else [])
            + (self._aux.param_groups if self._aux is not None else [])
        )
        self.state: dict[Any, Any] = {}
        self._optimizer_step_pre_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_step_post_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_state_dict_pre_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_state_dict_post_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_load_state_dict_pre_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_load_state_dict_post_hooks: dict[int, Callable[..., Any]] = {}
        self._patch_step_function()

    @property
    def muon_param_count(self) -> int:
        """Total scalar elements optimized by Muon."""
        if self._muon is None:
            return 0
        return sum(p.numel() for group in self._muon.param_groups for p in group["params"])

    @property
    def aux_param_count(self) -> int:
        """Total scalar elements optimized by auxiliary AdamW."""
        if self._aux is None:
            return 0
        return sum(p.numel() for group in self._aux.param_groups for p in group["params"])

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._muon is not None:
            self._muon.zero_grad(set_to_none=set_to_none)
        if self._aux is not None:
            self._aux.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _apply_grokfast(self) -> None:
        # Grokfast-EMA (Lee et al., 2024): mu_t = alpha * mu_{t-1} + (1 - alpha) * g_t; g_t <- g_t + lamb * mu_t
        alpha = self._grokfast_alpha
        lamb = self._grokfast_lamb
        idx = 0
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    ema = self._grokfast_ema.get(idx)
                    if ema is None or ema.shape != param.grad.shape or ema.device != param.grad.device:
                        ema = param.grad.detach().clone()
                        self._grokfast_ema[idx] = ema
                    else:
                        ema.mul_(alpha).add_(param.grad, alpha=1.0 - alpha)
                    param.grad.add_(ema, alpha=lamb)
                idx += 1

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._grokfast_enabled:
            self._apply_grokfast()
        if self._muon is not None:
            self._muon.step()
        if self._aux is not None:
            self._aux.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self._muon.state_dict() if self._muon is not None else None,
            "aux": self._aux.state_dict() if self._aux is not None else None,
            "grokfast_ema": {k: v.clone() for k, v in self._grokfast_ema.items()},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._muon is not None and state_dict.get("muon") is not None:
            self._muon.load_state_dict(state_dict["muon"])
        if self._aux is not None and state_dict.get("aux") is not None:
            self._aux.load_state_dict(state_dict["aux"])
        if "grokfast_ema" in state_dict and state_dict["grokfast_ema"] is not None:
            self._grokfast_ema = {int(k): v.clone() for k, v in state_dict["grokfast_ema"].items()}
        # Re-bind unified param_groups list in case load_state_dict replaced dicts.
        self.param_groups = (
            (self._muon.param_groups if self._muon is not None else [])
            + (self._aux.param_groups if self._aux is not None else [])
        )
