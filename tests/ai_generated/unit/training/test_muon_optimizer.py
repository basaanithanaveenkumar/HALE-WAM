"""Tests for Muon optimizer registration, config integration, and hybrid Muon+AdamW stepping."""

from __future__ import annotations

import pytest
import torch
from hale_core.registry import OPTIMIZERS
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.core.config.sections.train import VLATrainConfig
from Halo_VLA.core.exceptions import HaloVLAConfigError
from Halo_VLA.training.optimizers import (
    MuonWithAuxAdamW,
    OptimizerFactory,
    split_muon_parameters,
)
from Halo_VLA.training.train_arg_parser import parse_args


class _ToyVLA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.hidden = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.lm_head = nn.Linear(8, 16, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.hidden(self.embed(ids)))
        return self.lm_head(x)


def test_muon_optimizer_is_registered_and_default_in_config_and_cli() -> None:
    assert "muon_aux_adamw" in OPTIMIZERS
    assert OPTIMIZERS.get("muon_aux_adamw") is MuonWithAuxAdamW

    cfg = VLATrainConfig()
    assert cfg.optimizer.choice == "muon"
    assert cfg.optimizer.momentum == 0.95
    assert cfg.optimizer.nesterov is True
    assert cfg.optimizer.ns_steps == 5
    assert cfg.optimizer.adjust_lr_fn == "match_rms_adamw"
    assert cfg.optimizer.beta1 == 0.9
    assert cfg.optimizer.beta2 == 0.95

    args = parse_args([])
    assert args.optimizer == "muon"
    assert args.muon_momentum == 0.95
    assert args.muon_ns_steps == 5
    assert args.muon_adjust_lr_fn == "match_rms_adamw"


def test_master_pretrain_yaml_forwards_muon_config() -> None:
    run = load_vla_config("configs/nimbus/pretrain.yaml")
    train_args = run.train_arguments()
    assert train_args["optimizer"] == "muon"
    assert train_args["muon_momentum"] == 0.98
    assert train_args["muon_nesterov"] is True
    assert train_args["muon_ns_steps"] == 5
    assert train_args["muon_adjust_lr_fn"] == "match_rms_adamw"
    assert train_args["muon_grokfast_enabled"] is False
    assert train_args["muon_grokfast_alpha"] == 0.98
    assert train_args["muon_grokfast_lamb"] == 2.0

    mid = load_vla_config("configs/nimbus/midtrain.yaml")
    mid_args = mid.train_arguments()
    assert mid_args["optimizer"] == "muon"
    assert mid_args["muon_momentum"] == 0.98
    assert mid_args["muon_grokfast_enabled"] is False
    assert mid_args["muon_grokfast_alpha"] == 0.98
    assert mid_args["muon_grokfast_lamb"] == 2.0
    assert train_args["finetune_lr"] == pytest.approx(2.5e-5)
    assert mid_args["finetune_lr"] == pytest.approx(1.5e-5)


def test_separate_finetune_lr_for_lora_params_muon_and_adamw() -> None:
    class _ToyLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(8, 8)
            self.lora_A = nn.Parameter(torch.randn(4, 8))
            self.lora_B = nn.Parameter(torch.zeros(8, 4))

    model = _ToyLoRA()
    args = parse_args(["--optimizer", "muon", "--lr", "1e-4", "--finetune_lr", "2e-5"])
    opt = OptimizerFactory.build(model, model.parameters(), args)
    assert isinstance(opt, MuonWithAuxAdamW)

    lora_ids = {id(model.lora_A), id(model.lora_B)}
    head_id = id(model.head.weight)
    lr_by_id = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    assert lr_by_id[head_id] == pytest.approx(1e-4)
    for lid in lora_ids:
        assert lr_by_id[lid] == pytest.approx(2e-5)

    # CosineAnnealingLR decays both groups proportionally.
    sched = CosineAnnealingLR(opt, T_max=10)
    for _ in range(5):
        opt.step()
        sched.step()
    decayed_by_id = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    assert decayed_by_id[id(model.lora_A)] < decayed_by_id[head_id]
    assert decayed_by_id[id(model.lora_A)] / decayed_by_id[head_id] == pytest.approx(0.2)

    # AdamW also separates LoRA parameters into finetune_lr.
    adam_args = parse_args(["--optimizer", "adamw", "--lr", "1e-4", "--finetune_lr", "1e-5"])
    adam_opt = OptimizerFactory.build(model, model.parameters(), adam_args)
    adam_lrs = {id(p): g["lr"] for g in adam_opt.param_groups for p in g["params"]}
    assert adam_lrs[head_id] == pytest.approx(1e-4)
    assert adam_lrs[id(model.lora_A)] == pytest.approx(1e-5)

    # Omitting --finetune_lr defaults LoRA parameters to 75% of lr.
    default_args = parse_args(["--optimizer", "adamw", "--lr", "1e-4"])
    default_opt = OptimizerFactory.build(model, model.parameters(), default_args)
    default_lrs = {id(p): g["lr"] for g in default_opt.param_groups for p in g["params"]}
    assert default_lrs[head_id] == pytest.approx(1e-4)
    assert default_lrs[id(model.lora_A)] == pytest.approx(7.5e-5)


def test_muon_grokfast_ema_amplifies_and_persists_state() -> None:
    model = _ToyVLA()
    args = parse_args([
        "--optimizer", "muon",
        "--lr", "0.01",
        "--muon_grokfast_enabled",
        "--muon_grokfast_alpha", "0.9",
        "--muon_grokfast_lamb", "2.0",
    ])
    opt = OptimizerFactory.build(model, model.parameters(), args)
    assert isinstance(opt, MuonWithAuxAdamW)

    # First step initializes EMA to g and amplifies g -> g + 2.0 * g = 3.0 * g.
    g1 = torch.ones_like(model.hidden.weight)
    model.hidden.weight.grad = g1.clone()
    opt._apply_grokfast()
    torch.testing.assert_close(model.hidden.weight.grad, torch.full_like(g1, 3.0))

    # Second step updates EMA: 0.9 * 1.0 + 0.1 * 2.0 = 1.1; g -> 2.0 + 2.0 * 1.1 = 4.2.
    g2 = torch.full_like(model.hidden.weight, 2.0)
    model.hidden.weight.grad = g2.clone()
    opt._apply_grokfast()
    torch.testing.assert_close(model.hidden.weight.grad, torch.full_like(g2, 4.2))

    # EMA persists across state_dict / load_state_dict.
    saved = opt.state_dict()
    assert len(saved["grokfast_ema"]) == 1
    opt2 = OptimizerFactory.build(model, model.parameters(), args)
    opt2.load_state_dict(saved)
    torch.testing.assert_close(opt2._grokfast_ema[0], opt._grokfast_ema[0])


def test_split_muon_parameters_routes_only_2d_hidden_weights() -> None:
    model = _ToyVLA()
    muon_params, aux_decay, aux_no_decay = split_muon_parameters(model)

    muon_ids = {id(p) for p in muon_params}
    aux_decay_ids = {id(p) for p in aux_decay}
    aux_no_decay_ids = {id(p) for p in aux_no_decay}

    assert id(model.hidden.weight) in muon_ids
    assert id(model.embed.weight) in aux_decay_ids
    assert id(model.lm_head.weight) in aux_decay_ids
    assert id(model.conv.weight) in aux_decay_ids
    assert id(model.hidden.bias) in aux_no_decay_ids
    assert id(model.norm.weight) in aux_no_decay_ids
    assert id(model.norm.bias) in aux_no_decay_ids


def test_muon_with_aux_adamw_steps_schedules_and_checkpoints() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _ToyVLA().to(device)
    args = parse_args(["--optimizer", "muon", "--lr", "0.01"])
    optimizer = OptimizerFactory.build(model, model.parameters(), args)
    assert isinstance(optimizer, MuonWithAuxAdamW)
    assert optimizer.muon_param_count == model.hidden.weight.numel()

    scheduler = CosineAnnealingLR(optimizer, T_max=10)
    ids = torch.randint(0, 16, (4, 6), device=device)
    target = torch.randint(0, 16, (4, 6), device=device)

    losses = []
    for _ in range(5):
        optimizer.zero_grad()
        logits = model(ids)
        loss = nn.functional.cross_entropy(logits.view(-1, 16), target.view(-1))
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    state = optimizer.state_dict()
    assert state["muon"] is not None and state["aux"] is not None

    optimizer2 = OptimizerFactory.build(model, model.parameters(), args)
    optimizer2.load_state_dict(state)
    assert optimizer2.param_groups[0]["lr"] == pytest.approx(optimizer.param_groups[0]["lr"])


def test_optimizer_factory_supports_all_choices_and_rejects_unknown() -> None:
    model = _ToyVLA()
    for choice in ("muon", "adamw", "adam", "sgd"):
        args = parse_args(["--optimizer", choice])
        opt = OptimizerFactory.build(model, model.parameters(), args)
        assert isinstance(opt, torch.optim.Optimizer)

    bad_args = parse_args([])
    bad_args.optimizer = "nope"
    with pytest.raises(HaloVLAConfigError, match="Unknown optimizer"):
        OptimizerFactory.build(model, model.parameters(), bad_args)
