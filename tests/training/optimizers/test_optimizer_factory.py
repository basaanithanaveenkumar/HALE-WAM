"""Tests for OptimizerFactory and pretrained-backbone parameter routing.

Covers Spec B requirement 1:
- ``is_pretrained_backbone_parameter(name)`` returns True for ``lora_`` params,
  top-level ``vlm.`` / ``language.`` params, and nested ``.vlm.`` / ``.language.`` params.
- ``OptimizerFactory.build()`` with ``optimizer="adamw"``, ``lr=1e-4``,
  ``finetune_lr=1.5e-5``, ``weight_decay=0.01``, ``model.config.nimbus_lr_scale=0.5``:
  - ``vlm.*`` / nested ``.vlm.*`` full-FT params get ``(lr=1.5e-5, weight_decay=0.0)``.
  - ``nimbus_transformer.*`` 2D params get ``(lr=5e-5, weight_decay=0.01)`` and 1D get
    ``(lr=5e-5, weight_decay=0.0)``.
  - Fresh head 2D params get ``(lr=1e-4, weight_decay=0.01)`` and 1D get
    ``(lr=1e-4, weight_decay=0.0)``.
- When ``finetune_lr=None`` and full-FT pretrained weights are trainable (even when
  LoRA params are also trainable), ``finetune_lr`` defaults to ``0.25 * lr``.
- Explicit ``model.config.nimbus_lr_scale = 0.0`` is preserved as ``0.0``.
- On ``optimizer="muon"``, full-FT pretrained 2D params are routed into the finetune
  group (``finetune_lr``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.training.optimizers.muon_aux_adamw import (
    MuonWithAuxAdamW,
    is_pretrained_backbone_parameter,
    split_muon_parameters_with_finetune,
)
from Navik_VLA.training.optimizers.optimizer_factory import OptimizerFactory


def _make_args(**overrides: Any) -> SimpleNamespace:
    """Build a minimal Namespace containing all schema fields read by OptimizerFactory."""
    defaults: dict[str, Any] = {
        "optimizer": "adamw",
        "lr": 1e-4,
        "finetune_lr": 1.5e-5,
        "weight_decay": 0.01,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1e-8,
        "muon_momentum": 0.95,
        "muon_nesterov": True,
        "muon_ns_steps": 5,
        "muon_ns_coefficients": (3.4445, -4.775, 2.0315),
        "muon_eps": 1e-7,
        "muon_adjust_lr_fn": "match_rms_adamw",
        "muon_aux_fused": False,
        "muon_aux_foreach": False,
        "muon_grokfast_enabled": False,
        "muon_grokfast_alpha": 0.98,
        "muon_grokfast_lamb": 2.0,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class _DummyVLA(nn.Module):
    """Minimal CPU model covering VLM, nested VLM, LoRA, Nimbus, and fresh head params."""

    def __init__(self, nimbus_lr_scale: float | None = 0.5) -> None:
        super().__init__()
        self.config = SimpleNamespace(nimbus_lr_scale=nimbus_lr_scale)
        # Top-level pretrained backbone (full-FT)
        self.vlm = nn.ModuleDict({"proj": nn.Linear(4, 4, bias=False)})
        # Nested pretrained backbone (full-FT)
        self.backbone = nn.ModuleDict({"vlm": nn.ModuleDict({"mlp": nn.Linear(4, 4, bias=False)})})
        # LoRA adapter parameter inside a non-VLM container
        self.adapter = nn.ModuleDict({"lora_A": nn.Linear(4, 2, bias=False)})
        # Looped NimbusTransformer bridge (2D weight + 1D norm/bias)
        self.nimbus_transformer = nn.ModuleDict({"block": nn.Linear(4, 4, bias=True)})
        # Fresh head (2D weight + 1D bias)
        self.action_head = nn.Linear(4, 4, bias=True)


def _group_by_param_id(optimizer: torch.optim.Optimizer) -> dict[int, dict[str, Any]]:
    """Map each parameter's ``id(p)`` to the param group containing it."""
    mapping: dict[int, dict[str, Any]] = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            mapping[id(param)] = group
    return mapping


@pytest.mark.parametrize(
    "name",
    [
        "adapter.lora_A.weight",
        "backbone.layers.0.lora_B.default.weight",
        "lora_up.weight",
        "vlm.model.layers.0.self_attn.q_proj.weight",
        "language.layers.0.mlp.weight",
        "backbone.vlm.proj.weight",
        "encoder.language.norm.weight",
        "wrapper.inner.vlm.layers.2.weight",
    ],
)
def test_is_pretrained_backbone_parameter_positive(name: str) -> None:
    """Spec B.1: returns True for lora_, top-level vlm./language., and nested .vlm./.language."""
    assert is_pretrained_backbone_parameter(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "action_head.weight",
        "action_head.bias",
        "nimbus_transformer.block.weight",
        "visual_vlm_adapter.weight",
        "my_language_head.weight",
        "decoder.proj.weight",
    ],
)
def test_is_pretrained_backbone_parameter_negative(name: str) -> None:
    """Spec B.1: returns False for fresh heads, Nimbus, and non-segment substring matches."""
    assert is_pretrained_backbone_parameter(name) is False


def test_adamw_param_group_routing_and_weight_decay() -> None:
    """Spec B.1: adamw assigns exact (lr, weight_decay) to vlm, nimbus, and fresh head."""
    torch.manual_seed(0)
    model = _DummyVLA(nimbus_lr_scale=0.5)
    args = _make_args(
        optimizer="adamw",
        lr=1e-4,
        finetune_lr=1.5e-5,
        weight_decay=0.01,
    )
    opt = OptimizerFactory.build(model, list(model.parameters()), args)
    groups = _group_by_param_id(opt)

    # Top-level and nested vlm.* full-FT params -> (lr=1.5e-5, weight_decay=0.0)
    vlm_top = groups[id(model.vlm["proj"].weight)]
    vlm_nested = groups[id(model.backbone["vlm"]["mlp"].weight)]
    lora_param = groups[id(model.adapter["lora_A"].weight)]
    assert vlm_top["lr"] == pytest.approx(1.5e-5)
    assert vlm_top["weight_decay"] == pytest.approx(0.0)
    assert vlm_nested["lr"] == pytest.approx(1.5e-5)
    assert vlm_nested["weight_decay"] == pytest.approx(0.0)
    assert lora_param["lr"] == pytest.approx(1.5e-5)
    assert lora_param["weight_decay"] == pytest.approx(0.01)

    # nimbus_transformer.* 2D -> (5e-5, 0.01), 1D -> (5e-5, 0.0)
    nimbus_2d = groups[id(model.nimbus_transformer["block"].weight)]
    nimbus_1d = groups[id(model.nimbus_transformer["block"].bias)]
    assert nimbus_2d["lr"] == pytest.approx(5e-5)
    assert nimbus_2d["weight_decay"] == pytest.approx(0.01)
    assert nimbus_1d["lr"] == pytest.approx(5e-5)
    assert nimbus_1d["weight_decay"] == pytest.approx(0.0)

    # Fresh head 2D -> (1e-4, 0.01), 1D -> (1e-4, 0.0)
    head_2d = groups[id(model.action_head.weight)]
    head_1d = groups[id(model.action_head.bias)]
    assert head_2d["lr"] == pytest.approx(1e-4)
    assert head_2d["weight_decay"] == pytest.approx(0.01)
    assert head_1d["lr"] == pytest.approx(1e-4)
    assert head_1d["weight_decay"] == pytest.approx(0.0)


def test_finetune_lr_none_defaults_to_quarter_lr_with_full_ft_and_lora() -> None:
    """Spec B.1: finetune_lr=None defaults to 0.25 * lr when full-FT + LoRA are trainable."""
    torch.manual_seed(1)
    model = _DummyVLA(nimbus_lr_scale=0.5)
    args = _make_args(optimizer="adamw", lr=2e-4, finetune_lr=None, weight_decay=0.01)
    opt = OptimizerFactory.build(model, list(model.parameters()), args)
    groups = _group_by_param_id(opt)

    expected_ft_lr = 0.25 * 2e-4
    assert groups[id(model.vlm["proj"].weight)]["lr"] == pytest.approx(expected_ft_lr)
    assert groups[id(model.backbone["vlm"]["mlp"].weight)]["lr"] == pytest.approx(expected_ft_lr)
    assert groups[id(model.adapter["lora_A"].weight)]["lr"] == pytest.approx(expected_ft_lr)
    assert groups[id(model.action_head.weight)]["lr"] == pytest.approx(2e-4)


def test_nimbus_lr_scale_zero_is_preserved() -> None:
    """Spec B.1: explicit model.config.nimbus_lr_scale = 0.0 stays 0.0 (not coerced to 1.0)."""
    torch.manual_seed(2)
    model = _DummyVLA(nimbus_lr_scale=0.0)
    args = _make_args(optimizer="adamw", lr=1e-4, finetune_lr=1.5e-5, weight_decay=0.01)
    opt = OptimizerFactory.build(model, list(model.parameters()), args)
    groups = _group_by_param_id(opt)

    assert groups[id(model.nimbus_transformer["block"].weight)]["lr"] == pytest.approx(0.0)
    assert groups[id(model.nimbus_transformer["block"].bias)]["lr"] == pytest.approx(0.0)
    assert groups[id(model.action_head.weight)]["lr"] == pytest.approx(1e-4)


def test_muon_routes_full_ft_pretrained_2d_params_to_finetune_group() -> None:
    """Spec B.1: on optimizer='muon', full-FT pretrained 2D params enter the finetune group."""
    torch.manual_seed(3)
    model = _DummyVLA(nimbus_lr_scale=0.5)

    muon_normal, muon_finetune, *_ = split_muon_parameters_with_finetune(model)
    normal_ids = {id(p) for p in muon_normal}
    finetune_ids = {id(p) for p in muon_finetune}
    assert id(model.vlm["proj"].weight) in finetune_ids
    assert id(model.backbone["vlm"]["mlp"].weight) in finetune_ids
    assert id(model.action_head.weight) in normal_ids

    args = _make_args(
        optimizer="muon",
        lr=1e-4,
        finetune_lr=1.5e-5,
        weight_decay=0.01,
    )
    opt = OptimizerFactory.build(model, list(model.parameters()), args)
    assert isinstance(opt, MuonWithAuxAdamW)

    groups = _group_by_param_id(opt)
    assert groups[id(model.vlm["proj"].weight)]["lr"] == pytest.approx(1.5e-5)
    assert groups[id(model.vlm["proj"].weight)]["weight_decay"] == pytest.approx(0.0)
    assert groups[id(model.backbone["vlm"]["mlp"].weight)]["lr"] == pytest.approx(1.5e-5)
    assert groups[id(model.backbone["vlm"]["mlp"].weight)]["weight_decay"] == pytest.approx(0.0)
    assert groups[id(model.nimbus_transformer["block"].weight)]["lr"] == pytest.approx(5e-5)
    assert groups[id(model.nimbus_transformer["block"].bias)]["lr"] == pytest.approx(5e-5)
    assert groups[id(model.action_head.weight)]["lr"] == pytest.approx(1e-4)


def test_muon_preserves_nimbus_lr_scale_zero() -> None:
    """Spec B.1: on optimizer='muon', explicit nimbus_lr_scale=0.0 keeps nimbus lr at 0.0."""
    torch.manual_seed(4)
    model = _DummyVLA(nimbus_lr_scale=0.0)
    args = _make_args(
        optimizer="muon",
        lr=1e-4,
        finetune_lr=1.5e-5,
        weight_decay=0.01,
    )
    opt = OptimizerFactory.build(model, list(model.parameters()), args)
    assert isinstance(opt, MuonWithAuxAdamW)

    groups = _group_by_param_id(opt)
    assert groups[id(model.nimbus_transformer["block"].weight)]["lr"] == pytest.approx(0.0)
    assert groups[id(model.nimbus_transformer["block"].bias)]["lr"] == pytest.approx(0.0)
    assert groups[id(model.vlm["proj"].weight)]["lr"] == pytest.approx(1.5e-5)
    assert groups[id(model.vlm["proj"].weight)]["weight_decay"] == pytest.approx(0.0)
    assert groups[id(model.action_head.weight)]["lr"] == pytest.approx(1e-4)


def test_finetune_lr_none_lora_only_defaults_to_three_quarters_lr() -> None:
    """Spec B.1: finetune_lr=None with only LoRA trainable defaults finetune_lr to 0.75 * lr."""
    torch.manual_seed(5)
    model = _DummyVLA(nimbus_lr_scale=0.5)
    for param in model.vlm.parameters():
        param.requires_grad_(False)
    for param in model.backbone["vlm"].parameters():
        param.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    args = _make_args(optimizer="adamw", lr=2e-4, finetune_lr=None, weight_decay=0.01)
    opt = OptimizerFactory.build(model, trainable, args)
    groups = _group_by_param_id(opt)

    assert groups[id(model.adapter["lora_A"].weight)]["lr"] == pytest.approx(0.75 * 2e-4)
    assert groups[id(model.action_head.weight)]["lr"] == pytest.approx(2e-4)
    assert id(model.vlm["proj"].weight) not in groups
    assert id(model.backbone["vlm"]["mlp"].weight) not in groups


def test_finetune_lr_none_with_no_pretrained_or_lora_trainable() -> None:
    """Edge case: finetune_lr=None when no pretrained/LoRA params are trainable still builds."""
    torch.manual_seed(6)
    model = _DummyVLA(nimbus_lr_scale=0.5)
    for param in model.vlm.parameters():
        param.requires_grad_(False)
    for param in model.backbone["vlm"].parameters():
        param.requires_grad_(False)
    for param in model.adapter.parameters():
        param.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    args = _make_args(optimizer="adamw", lr=2e-4, finetune_lr=None, weight_decay=0.01)
    opt = OptimizerFactory.build(model, trainable, args)
    groups = _group_by_param_id(opt)

    assert groups[id(model.action_head.weight)]["lr"] == pytest.approx(2e-4)
    assert groups[id(model.nimbus_transformer["block"].weight)]["lr"] == pytest.approx(1e-4)
    assert id(model.vlm["proj"].weight) not in groups
    assert id(model.adapter["lora_A"].weight) not in groups


def test_unsupported_optimizer_raises_config_error() -> None:
    """Invalid input: unknown optimizer name raises NavikVLAConfigError."""
    model = _DummyVLA()
    args = _make_args(optimizer="nonexistent_opt")
    with pytest.raises(NavikVLAConfigError):
        OptimizerFactory.build(model, list(model.parameters()), args)
