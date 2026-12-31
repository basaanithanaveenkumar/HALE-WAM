"""Tests for Causal Confusion in Imitation Learning (de Haan et al., 2019)."""
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from Halo_VLA.rl.algorithms.causal_il.causal_il_config import CausalILConfig
from Halo_VLA.rl.algorithms.causal_il.causal_intervention_probe import (
    CausalInterventionProbe,
)
from Halo_VLA.rl.algorithms.causal_il.causal_mask_regularizer import (
    CausalMaskRegularizer,
)
from Halo_VLA.rl.registry import ALGORITHMS


def test_causal_il_config_validation() -> None:
    """Valid configs succeed; out-of-range fields or spurious indices fail."""
    cfg = CausalILConfig(obs_dim=8, spurious_indices=[0, 7])
    assert cfg.obs_dim == 8
    assert cfg.spurious_indices == [0, 7]

    with pytest.raises(ValidationError):
        CausalILConfig(obs_dim=0)

    with pytest.raises(ValidationError):
        CausalILConfig(obs_dim=8, history_dropout_prob=1.5)

    with pytest.raises(ValidationError):
        CausalILConfig(obs_dim=8, mask_prob=-0.1)

    with pytest.raises(ValidationError):
        CausalILConfig(obs_dim=8, num_candidate_graphs=0)

    with pytest.raises(ValidationError):
        CausalILConfig(obs_dim=8, spurious_indices=[-1])

    with pytest.raises(ValidationError):
        CausalILConfig(obs_dim=8, spurious_indices=[8])


def test_causal_mask_regularizer_sample_masks_active_dim_and_determinism() -> None:
    """Sampled binary masks keep at least one active dim per row and are deterministic."""
    cfg = CausalILConfig(obs_dim=6, mask_prob=0.05)
    reg = CausalMaskRegularizer(cfg)

    gen1 = torch.Generator().manual_seed(42)
    gen2 = torch.Generator().manual_seed(42)
    m1 = reg.sample_masks(batch_size=32, generator=gen1)
    m2 = reg.sample_masks(batch_size=32, generator=gen2)

    assert m1.shape == (32, 6)
    assert torch.equal(m1, m2)
    assert torch.all((m1 == 0.0) | (m1 == 1.0))
    assert torch.all(m1.sum(dim=-1) >= 1.0)


def test_causal_mask_regularizer_apply_mask_and_forward_shapes() -> None:
    """Conditioning zeros masked dims and concatenates the mask to [B, 2*D]."""
    torch.manual_seed(0)
    cfg = CausalILConfig(obs_dim=6, mask_prob=0.5)
    reg = CausalMaskRegularizer(cfg)
    obs = torch.randn(4, 6)
    mask = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ]
    )

    conditioned, out_mask = reg(obs, mask=mask, apply_dropout=False)

    assert conditioned.shape == (4, 12)
    assert out_mask.shape == (4, 6)
    assert torch.allclose(conditioned[:, :6], obs * mask)
    assert torch.allclose(conditioned[:, 6:], mask)


def test_causal_mask_regularizer_history_dropout_train_vs_eval() -> None:
    """History dropout zeros spurious dims during train and is a no-op in eval."""
    torch.manual_seed(1)
    cfg = CausalILConfig(obs_dim=6, history_dropout_prob=1.0, spurious_indices=[4, 5])
    reg = CausalMaskRegularizer(cfg)
    obs = torch.ones(4, 6)

    reg.train()
    gen = torch.Generator().manual_seed(7)
    dropped = reg.apply_history_dropout(obs, generator=gen)
    assert torch.allclose(dropped[:, :4], torch.ones(4, 4))
    assert torch.allclose(dropped[:, 4:], torch.zeros(4, 2))

    reg.eval()
    unchanged = reg.apply_history_dropout(obs, generator=gen)
    assert torch.equal(unchanged, obs)


def test_causal_mask_regularizer_masked_bc_loss_gradient_flow() -> None:
    """masked_bc_loss returns finite scalar tensors and propagates gradients."""
    torch.manual_seed(2)
    cfg = CausalILConfig(obs_dim=6, mask_prob=0.5, intervention_weight=0.5)
    reg = CausalMaskRegularizer(cfg)
    policy = nn.Linear(12, 3)
    obs = torch.randn(8, 6)
    expert_actions = torch.randn(8, 3)

    losses = reg.masked_bc_loss(policy, obs, expert_actions)

    assert isinstance(losses, dict)
    assert len(losses) >= 1
    for val in losses.values():
        assert torch.is_tensor(val)
        assert torch.isfinite(val).all()

    total_loss = losses.get("loss", next(iter(losses.values())))
    total_loss.backward()
    assert policy.weight.grad is not None
    assert torch.isfinite(policy.weight.grad).all()
    assert policy.weight.grad.abs().sum().item() > 0.0


def test_causal_intervention_probe_registry() -> None:
    """CausalInterventionProbe is registered under 'causal_il' in ALGORITHMS."""
    assert ALGORITHMS.get("causal_il") is CausalInterventionProbe


def test_causal_intervention_probe_distinguishes_spurious_vs_causal_policy() -> None:
    """probe() assigns higher spurious sensitivity to a spurious-reliant policy."""
    torch.manual_seed(3)
    cfg = CausalILConfig(obs_dim=6, spurious_indices=[4, 5])
    probe = CausalInterventionProbe(cfg)
    obs = torch.randn(16, 6)

    causal_policy = nn.Linear(6, 2, bias=False)
    spurious_policy = nn.Linear(6, 2, bias=False)
    with torch.no_grad():
        causal_policy.weight.zero_()
        causal_policy.weight[:, :4] = 1.0
        spurious_policy.weight.zero_()
        spurious_policy.weight[:, 4:] = 1.0

    gen_c = torch.Generator().manual_seed(11)
    gen_s = torch.Generator().manual_seed(11)
    res_causal = probe.probe(
        causal_policy, obs, spurious_indices=[4, 5], perturb_std=1.0, generator=gen_c
    )
    res_spurious = probe.probe(
        spurious_policy, obs, spurious_indices=[4, 5], perturb_std=1.0, generator=gen_s
    )

    assert isinstance(res_causal, dict) and isinstance(res_spurious, dict)
    spurious_keys = [k for k in res_spurious if "spurious" in k.lower()]
    causal_keys = [k for k in res_causal if "causal" in k.lower()]
    assert spurious_keys, f"Expected a spurious metric key in {res_spurious}"
    assert causal_keys, f"Expected a causal metric key in {res_causal}"

    assert res_spurious[spurious_keys[0]] > res_causal[spurious_keys[0]]
    assert res_causal[causal_keys[0]] > res_spurious[causal_keys[0]]


def test_causal_intervention_probe_select_graph() -> None:
    """select_graph() picks the highest-scoring (or lowest-scoring) candidate mask."""
    cfg = CausalILConfig(obs_dim=6, num_candidate_graphs=4, spurious_indices=[4, 5])
    probe = CausalInterventionProbe(cfg)
    masks = probe.build_candidate_graphs(obs_dim=6, spurious_indices=[4, 5], seed=0)

    assert masks.shape == (4, 6)
    assert torch.all((masks == 0.0) | (masks == 1.0))

    scores = [0.2, 0.95, 0.5, 0.1]
    best_idx, best_mask = probe.select_graph(scores, candidate_masks=masks, mode="max")
    assert best_idx == 1
    assert torch.equal(best_mask, masks[1])

    min_idx, min_mask = probe.select_graph(scores, candidate_masks=masks, mode="min")
    assert min_idx == 3
    assert torch.equal(min_mask, masks[3])
