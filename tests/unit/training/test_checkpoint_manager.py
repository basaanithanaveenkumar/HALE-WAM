"""Unit tests for CheckpointManager empty-state guards and PEFT LoRA warm-start round-trips."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.training.checkpoint_loader import CheckpointLoader
from Navik_VLA.training.checkpoint_manager import CheckpointManager
from Navik_VLA.training.lora_checkpoint import LoRACheckpoint
from Navik_VLA.training.warm_start_loader import WarmStartLoader


class _DummyState:
    """Minimal optimizer/scheduler/scaler stub implementing ``state_dict``."""

    def state_dict(self) -> dict[str, object]:
        return {}


class _ParameterlessModule(nn.Module):
    """Module with zero parameters or buffers whose base state dict is empty."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x  # (B, D) -> (B, D)


class _LoRAOnlyEMA:
    """EMA stub whose state dict contains only LoRA keys so base filtering yields empty."""

    def ema_state_dict(self, network: nn.Module) -> dict[str, torch.Tensor]:
        return {"language.model.base_model.model.proj.lora_A.default.weight": torch.zeros(2, 4)}

    def state_dict(self) -> dict[str, object]:
        return {"decay": 0.999, "updates": 1, "shadow": {}}


class _TinyLM(nn.Module):
    """Tiny linear backbone wrapped by PEFT LoRA."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)  # (B, D) -> (B, D)


class _TinyLanguageWrapper(nn.Module):
    """Language submodule container matching ``LoRACheckpoint._find_llm_slot``."""

    def __init__(self, r: int, alpha: int, dim: int = 16) -> None:
        super().__init__()
        base = _TinyLM(dim)
        lora_cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=["proj"], bias="none")
        self.model = get_peft_model(base, lora_cfg)


class _TinyStageModel(nn.Module):
    """Tiny PEFT VLA model with an optional downstream ``ego_motion_head``."""

    def __init__(
        self,
        r: int,
        alpha: int,
        dim: int = 16,
        *,
        with_ego_motion_head: bool = False,
    ) -> None:
        super().__init__()
        self.language = _TinyLanguageWrapper(r=r, alpha=alpha, dim=dim)
        self.head = nn.Linear(dim, dim, bias=False)
        if with_ego_motion_head:
            self.ego_motion_head = nn.Linear(dim, 6, bias=True)
        self.config = NavikVLMConfig(llm_lora_r=r, llm_lora_alpha=alpha)

    def forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.language.model(x)  # (B, D) -> (B, D)
        return self.head(hidden)  # (B, D) -> (B, D)


def test_save_raises_on_empty_base_state_dict_and_writes_no_best_file(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, keep_last=1)  # initialize checkpoint manager
    empty_net = _ParameterlessModule()  # module with empty state_dict
    stub = _DummyState()  # reusable optimizer/scheduler/scaler stub

    with pytest.raises(ModelStateError, match="empty"):
        manager.save(
            epoch=0,
            global_step=1,
            config=NavikVLMConfig(),
            network=empty_net,
            optimizer=stub,
            scheduler=stub,
            scaler=stub,
            metric=0.5,
        )

    best_path = tmp_path / CheckpointManager.BEST_NAME
    assert not best_path.exists()
    assert list(tmp_path.glob("*.pt")) == []


def test_save_raises_when_ema_base_state_dict_is_empty(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, keep_last=1)  # initialize checkpoint manager
    net = nn.Linear(4, 4, bias=False)  # non-empty base network
    stub = _DummyState()  # reusable optimizer/scheduler/scaler stub
    empty_ema = _LoRAOnlyEMA()  # EMA whose filtered base state dict is empty

    with pytest.raises(ModelStateError, match="EMA"):
        manager.save(
            epoch=0,
            global_step=1,
            config=NavikVLMConfig(),
            network=net,
            optimizer=stub,
            scheduler=stub,
            scaler=stub,
            metric=0.25,
            ema=empty_ema,
        )

    best_ema_path = tmp_path / CheckpointManager.BEST_EMA_NAME
    assert not best_ema_path.exists()


def test_save_then_warm_start_peft_lora_round_trip_with_extra_head(tmp_path: Path) -> None:
    torch.manual_seed(42)
    sample_x = torch.randn(3, 16)  # shared probe input

    # Stage 1: train/populate LoRA and shared head, then save via CheckpointManager.
    src_model = _TinyStageModel(r=8, alpha=16, dim=16, with_ego_motion_head=False)
    with torch.no_grad():
        src_model.language.model.base_model.model.proj.lora_A.default.weight.normal_(std=0.2)
        src_model.language.model.base_model.model.proj.lora_B.default.weight.normal_(std=0.2)
        src_model.head.weight.copy_(torch.eye(16) * 1.25)
    expected_out = src_model.forward_shared(sample_x).detach()  # reference stage-1 output

    ckpt_dir = tmp_path / "stage1"
    manager = CheckpointManager(ckpt_dir, keep_last=1)
    stub = _DummyState()
    saved_path = manager.save(
        epoch=1,
        global_step=50,
        config=src_model.config,
        network=src_model,
        optimizer=stub,
        scheduler=stub,
        scaler=stub,
        metric=0.42,
    )

    best_path = ckpt_dir / CheckpointManager.BEST_NAME
    lora_cfg_path = ckpt_dir / LoRACheckpoint.LORA_DIR_NAME / "adapter_config.json"
    assert saved_path == best_path
    assert best_path.is_file()
    assert lora_cfg_path.is_file()

    payload = CheckpointLoader.load(best_path, map_location="cpu")
    assert payload["model_state_dict"]
    assert not any(LoRACheckpoint.is_lora_key(k) for k in payload["model_state_dict"])

    # Stage 2: target model with a different LoRA rank and a newly added ego_motion_head.
    dst_model = _TinyStageModel(r=4, alpha=8, dim=16, with_ego_motion_head=True)
    ego_weight_before = dst_model.ego_motion_head.weight.detach().clone()
    ego_bias_before = dst_model.ego_motion_head.bias.detach().clone()
    expected_missing_keys = len(dst_model.ego_motion_head.state_dict())  # weight + bias = 2

    report = WarmStartLoader.load(dst_model, best_path, config=dst_model.config)

    assert report.loaded > 0
    assert report.loaded == 2  # language.model.proj.weight + head.weight
    assert report.missing == expected_missing_keys
    assert report.unexpected == 0
    assert report.skipped_mismatched == 0
    assert dst_model.language.model.base_model.model.proj.lora_A.default.weight.shape == (4, 16)

    # Shared forward output matches stage 1 (base + merged LoRA) while new head remains intact.
    actual_out = dst_model.forward_shared(sample_x).detach()
    torch.testing.assert_close(actual_out, expected_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst_model.ego_motion_head.weight, ego_weight_before)
    torch.testing.assert_close(dst_model.ego_motion_head.bias, ego_bias_before)
