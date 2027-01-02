"""Stub-only unit tests for MoLoRAAdapter and MoLoRA config flag plumbing."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.layers.lora_linear import LoRALinear
from Navik_VLA.nn.layers.molora_linear import MoLoRALinear
from Navik_VLA.nn.models.molora_adapter import MoLoRAAdapter


class _TinyTransformerBlock(nn.Module):
    """Minimal module with targetable linears, MHA, and excluded leaves."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=2, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, 8)
        self.embed_tokens = nn.Linear(dim, dim)
        self.wte = nn.Linear(dim, dim)
        self.shared = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        v = self.v_proj(x)
        attn_out, _ = self.mha(q, q, v, need_weights=False)
        return self.lm_head(self.norm(attn_out))


def test_apply_default_wraps_non_excluded_and_freezes_base() -> None:
    """Default apply freezes base params and skips MHA.out_proj and excluded leaves."""
    model = _TinyTransformerBlock(dim=16)
    wrapped = MoLoRAAdapter.apply(model, num_experts=4, r=4, top_k=2)

    assert wrapped == 2
    assert isinstance(model.q_proj, MoLoRALinear)
    assert isinstance(model.v_proj, MoLoRALinear)
    assert isinstance(model.mha.out_proj, nn.Linear)
    assert not isinstance(model.mha.out_proj, MoLoRALinear)
    assert not isinstance(model.lm_head, MoLoRALinear)
    assert not isinstance(model.embed_tokens, MoLoRALinear)
    assert not isinstance(model.wte, MoLoRALinear)
    assert not isinstance(model.shared, MoLoRALinear)

    assert model.norm.weight.requires_grad is False
    assert model.lm_head.weight.requires_grad is False
    assert model.q_proj.base.weight.requires_grad is False
    assert model.q_proj.lora_a.requires_grad is True
    assert model.q_proj.lora_b.requires_grad is True
    assert model.q_proj.router.weight.requires_grad is True


def test_apply_with_target_modules_and_skips_already_wrapped() -> None:
    """target_modules wraps only matching leaves and skips MHA.out_proj and LoRA/MoLoRA."""
    model = _TinyTransformerBlock(dim=16)
    model.v_proj = LoRALinear(model.v_proj, r=4, alpha=8)

    wrapped = MoLoRAAdapter.apply(
        model,
        target_modules=["q_proj", "v_proj", "out_proj"],
        num_experts=3,
        r=4,
        top_k=1,
    )

    assert wrapped == 1
    assert isinstance(model.q_proj, MoLoRALinear)
    assert isinstance(model.v_proj, LoRALinear)
    assert not isinstance(model.v_proj, MoLoRALinear)
    assert not isinstance(model.mha.out_proj, MoLoRALinear)

    # Re-applying is idempotent and does not double-wrap.
    wrapped_again = MoLoRAAdapter.apply(model, target_modules=["q_proj"])
    assert wrapped_again == 0


def test_collect_aux_losses_and_expert_usage_summary() -> None:
    """collect_aux_losses and expert_usage_summary return empty before forward and populated after."""
    torch.manual_seed(0)
    model = _TinyTransformerBlock(dim=16)
    MoLoRAAdapter.apply(model, num_experts=4, r=4, top_k=2)

    assert MoLoRAAdapter.collect_aux_losses(model) == (None, None)
    assert MoLoRAAdapter.expert_usage_summary(model) == {}

    x = torch.randn(2, 5, 16)
    _ = model(x)

    bal, z = MoLoRAAdapter.collect_aux_losses(model)
    assert bal is not None and bal.ndim == 0 and torch.isfinite(bal) and bal.requires_grad
    assert z is not None and z.ndim == 0 and torch.isfinite(z) and z.requires_grad

    expected_bal = 0.5 * (model.q_proj.last_balance_loss + model.v_proj.last_balance_loss)
    expected_z = 0.5 * (model.q_proj.last_z_loss + model.v_proj.last_z_loss)
    assert torch.allclose(bal, expected_bal, atol=1e-6)
    assert torch.allclose(z, expected_z, atol=1e-6)

    usage = MoLoRAAdapter.expert_usage_summary(model)
    assert set(usage.keys()) == {"q_proj", "v_proj"}
    for probs in usage.values():
        assert len(probs) == 4
        assert all(isinstance(v, float) and v >= 0.0 for v in probs)
        assert abs(sum(probs) - 1.0) < 1e-5


def test_adapted_model_checkpoint_round_trip() -> None:
    """Adapted model state_dict round-trip reproduces exact outputs."""
    torch.manual_seed(11)
    src = _TinyTransformerBlock(dim=16)
    MoLoRAAdapter.apply(src, num_experts=4, r=4, top_k=2)
    with torch.no_grad():
        src.q_proj.lora_b.normal_(std=0.1)
        src.v_proj.lora_b.normal_(std=0.1)
    src.eval()

    dst = _TinyTransformerBlock(dim=16)
    MoLoRAAdapter.apply(dst, num_experts=4, r=4, top_k=2)
    dst.load_state_dict(src.state_dict())
    dst.eval()

    x = torch.randn(2, 4, 16)
    assert torch.equal(src(x), dst(x))


def test_navik_vlm_config_molora_defaults_and_validation() -> None:
    """NavikVLMConfig exposes MoLoRA defaults and rejects invalid MoLoRA settings."""
    cfg = NavikVLMConfig()
    assert cfg.llm_molora_enabled is False
    assert cfg.llm_molora_num_experts == 4
    assert cfg.llm_molora_top_k == 2
    assert cfg.llm_molora_routing == "top_k"
    assert cfg.llm_molora_router_temp == 1.0
    assert cfg.llm_molora_router_noise == 0.0
    assert cfg.llm_molora_balance_loss_weight == 0.01
    assert cfg.llm_molora_z_loss_weight == 0.001

    invalid_cases = [
        {"llm_molora_num_experts": 0},
        {"llm_molora_top_k": 0},
        {"llm_molora_num_experts": 2, "llm_molora_top_k": 3},
        {"llm_molora_routing": "invalid"},
        {"llm_molora_router_temp": 0.0},
        {"llm_molora_router_noise": -0.1},
        {"llm_molora_balance_loss_weight": -0.01},
        {"llm_molora_z_loss_weight": -0.001},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(NavikVLAConfigError):
            NavikVLMConfig(**kwargs)


def test_llm_config_molora_defaults_and_validation() -> None:
    """LLMConfig exposes MoLoRA defaults and rejects invalid combinations."""
    from pydantic import ValidationError

    from Navik_VLA.core.config.sections.model.llm_config import LLMConfig

    cfg = LLMConfig(choice="qwen3.5-0.8b")
    assert cfg.molora_enabled is False
    assert cfg.molora_num_experts == 4
    assert cfg.molora_top_k == 2
    assert cfg.molora_routing == "top_k"
    assert cfg.molora_router_temp == 1.0
    assert cfg.molora_router_noise == 0.0
    assert cfg.molora_balance_loss_weight == 0.01
    assert cfg.molora_z_loss_weight == 0.001

    with pytest.raises(ValidationError):
        LLMConfig(choice="qwen3.5-0.8b", molora_num_experts=2, molora_top_k=3)

    with pytest.raises(ValidationError):
        LLMConfig(choice="qwen3.5-0.8b", finetune="frozen", molora_enabled=True)

    with pytest.raises(ValidationError):
        LLMConfig(choice="qwen3.5-0.8b", finetune="full", molora_enabled=True)
