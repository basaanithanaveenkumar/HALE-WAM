"""Unit tests for separate LoRA persistence and cross-stage merge-and-rewrap."""

from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.training.lora_checkpoint import LoRACheckpoint
from Navik_VLA.training.warm_start_loader import WarmStartLoader


class _TinyLM(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _TinyLanguageWrapper(nn.Module):
    def __init__(self, r: int, alpha: int, dim: int = 16) -> None:
        super().__init__()
        base = _TinyLM(dim)
        cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=["proj"], bias="none")
        self.model = get_peft_model(base, cfg)


class _TinyVLA(nn.Module):
    def __init__(self, r: int, alpha: int, dim: int = 16) -> None:
        super().__init__()
        self.language = _TinyLanguageWrapper(r=r, alpha=alpha, dim=dim)
        self.head = nn.Linear(dim, dim, bias=False)
        self.config = NavikVLMConfig(llm_lora_r=r, llm_lora_alpha=alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.language.model(x))


def test_extract_base_state_dict_strips_lora_and_normalizes_keys() -> None:
    model = _TinyVLA(r=4, alpha=8)
    base_sd = LoRACheckpoint.extract_base_state_dict(model)

    assert not any(LoRACheckpoint.is_lora_key(k) for k in base_sd)
    assert "language.model.proj.weight" in base_sd
    assert "head.weight" in base_sd
    assert not any(".base_model.model." in k or ".base_layer." in k for k in base_sd)


def test_three_stage_lora_merge_and_rewrap_different_ranks(tmp_path: Path) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 16)

    # Stage 1: pretrain (r=8, alpha=16)
    s1 = _TinyVLA(r=8, alpha=16)
    with torch.no_grad():
        s1.language.model.base_model.model.proj.lora_A.default.weight.normal_(std=0.2)
        s1.language.model.base_model.model.proj.lora_B.default.weight.normal_(std=0.2)
        s1.head.weight.copy_(torch.eye(16) * 1.5)
    out1 = s1(x).detach()

    s1_dir = tmp_path / "pretrain"
    s1_dir.mkdir()
    s1_ckpt = s1_dir / "navik_vla_best.pt"
    torch.save({"model_state_dict": LoRACheckpoint.extract_base_state_dict(s1), "config": s1.config}, s1_ckpt)
    s1_lora = LoRACheckpoint.save_adapter(s1, s1_dir)
    assert s1_lora is not None and (s1_lora / "adapter_config.json").is_file()

    # Stage 2: midtrain (r=4, alpha=8) loads stage 1 base + merges stage 1 lora + rewraps r=4
    s2 = _TinyVLA(r=4, alpha=8)
    WarmStartLoader.load(s2, s1_ckpt, config=s2.config)
    assert s2.language.model.base_model.model.proj.lora_A.default.weight.shape == (4, 16)
    out2_init = s2(x).detach()
    torch.testing.assert_close(out2_init, out1, atol=1e-5, rtol=1e-5)

    # Train stage 2 LoRA further and save separately
    with torch.no_grad():
        s2.language.model.base_model.model.proj.lora_A.default.weight.normal_(std=0.15)
        s2.language.model.base_model.model.proj.lora_B.default.weight.normal_(std=0.15)
    out2_trained = s2(x).detach()

    s2_dir = tmp_path / "midtrain"
    s2_dir.mkdir()
    s2_ckpt = s2_dir / "navik_vla_best.pt"
    torch.save({"model_state_dict": LoRACheckpoint.extract_base_state_dict(s2), "config": s2.config}, s2_ckpt)
    s2_lora = LoRACheckpoint.save_adapter(s2, s2_dir)
    assert s2_lora is not None and (s2_lora / "adapter_config.json").is_file()

    # Stage 3: PPO (r=2, alpha=4) loads stage 2 base + merges stage 2 lora + rewraps r=2
    s3 = _TinyVLA(r=2, alpha=4)
    WarmStartLoader.load(s3, s2_ckpt, config=s3.config)
    assert s3.language.model.base_model.model.proj.lora_A.default.weight.shape == (2, 16)
    out3_init = s3(x).detach()
    torch.testing.assert_close(out3_init, out2_trained, atol=1e-5, rtol=1e-5)


def test_legacy_embedded_lora_merges_into_different_rank(tmp_path: Path) -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 16)

    # Simulate legacy checkpoint with lora_A/lora_B embedded directly in model_state_dict
    legacy = _TinyVLA(r=6, alpha=12)
    with torch.no_grad():
        legacy.language.model.base_model.model.proj.lora_A.default.weight.normal_(std=0.25)
        legacy.language.model.base_model.model.proj.lora_B.default.weight.normal_(std=0.25)
    out_legacy = legacy(x).detach()

    ckpt = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": legacy.state_dict(), "config": legacy.config}, ckpt)

    next_stage = _TinyVLA(r=3, alpha=6)
    WarmStartLoader.load(next_stage, ckpt, config=next_stage.config)
    assert next_stage.language.model.base_model.model.proj.lora_A.default.weight.shape == (3, 16)
    out_next = next_stage(x).detach()
    torch.testing.assert_close(out_next, out_legacy, atol=1e-5, rtol=1e-5)
