"""Unit tests for ActionStateNormalizer, EmbodimentSlots, opt-in delta/smoothness flags, and clean F_func_temporal."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from Navik_VLA.data.datasets.action_state_normalizer import ActionStateNormalizer
from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots
from Navik_VLA.nn.models.navik_vla.flow_action_head_mixin import FlowActionHeadMixin
from Navik_VLA.losses.composite.visual_prediction_loss import F_func_temporal


def test_embodiment_slots_are_disjoint_and_legacy_safe() -> None:
    m_ego = EmbodimentSlots.mask("egocentric", 70)
    m_air = EmbodimentSlots.mask("airbot_mmk2", 70)
    m_sim = EmbodimentSlots.mask("simulation_bc", 70)
    assert int(m_ego.sum()) == 20
    assert int(m_air.sum()) == 36
    assert int(m_sim.sum()) == 14
    # Strictly disjoint across all 70 dimensions.
    assert float((m_ego * m_air).sum()) == 0.0
    assert float((m_ego * m_sim).sum()) == 0.0
    assert float((m_air * m_sim).sum()) == 0.0
    assert float((m_ego + m_air + m_sim).min()) == 1.0

    packed = EmbodimentSlots.pack(np.arange(36, dtype=np.float32), "airbot_mmk2", 70)
    assert np.all(packed[:20] == 0.0)
    assert np.allclose(packed[20:56], np.arange(36, dtype=np.float32))
    assert np.all(packed[56:] == 0.0)

    # Legacy 36-D config falls back cleanly to [0:36].
    legacy = EmbodimentSlots.pack(np.ones(36, dtype=np.float32), "airbot_mmk2", 36)
    assert legacy.shape == (36,) and float(legacy.sum()) == 36.0


def test_action_state_normalizer_quantile_and_zscore_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    actions = rng.normal(loc=np.array([10.0, -5.0, 0.0]), scale=np.array([2.0, 0.5, 0.0]), size=(200, 3)).astype(np.float32)
    states = rng.normal(loc=2.0, scale=1.0, size=(200, 3)).astype(np.float32)

    for mode in ("quantile", "zscore"):
        norm = ActionStateNormalizer(mode=mode).fit(actions, states)
        path = norm.save(tmp_path / f"{mode}.json")
        loaded = ActionStateNormalizer.load(path)
        t_act = torch.from_numpy(actions[:8])
        roundtrip = loaded.unnormalize_action(loaded.normalize_action(t_act))
        assert torch.allclose(t_act, roundtrip, atol=1e-4)
        st_norm = loaded.normalize_state(states[:8])
        assert np.isfinite(st_norm).all()


def test_f_func_temporal_matches_clean_frame_motion() -> None:
    tgt = torch.randn(2, 4, 3, 8, 8)
    # Constant offset has identical frame-to-frame motion -> zero temporal loss.
    assert float(F_func_temporal(tgt + 5.0, tgt)) < 1e-6
    noisy = tgt + torch.randn_like(tgt) * 0.5
    assert float(F_func_temporal(noisy, tgt)) > 0.05


class _DummyFlowDecoder(nn.Module):
    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x_t)


class _DummyFlowModel(FlowActionHeadMixin):
    def __init__(self, delta: bool = False, smooth_w: float = 0.0) -> None:
        self.config = SimpleNamespace(
            delta_actions_enabled=delta,
            action_smoothness_weight=smooth_w,
            flow_sde_enabled=False,
        )
        self.action_chunk_size = 4
        self.action_dim = 2
        self.flow_num_ode_steps = 2
        self.flow_matching_action_decoder = _DummyFlowDecoder()


def test_flow_action_head_delta_and_smoothness_flags() -> None:
    torch.manual_seed(0)
    h = torch.zeros(1, 1, 8)
    tgt = torch.tensor([[[10.0, 20.0], [11.0, 21.0], [12.0, 22.0], [13.0, 23.0]]])
    mask = torch.ones(1, 4)
    state = torch.tensor([[[10.0, 20.0]]])

    m_off = _DummyFlowModel(delta=False, smooth_w=0.0)
    m_delta = _DummyFlowModel(delta=True, smooth_w=0.0)
    m_smooth = _DummyFlowModel(delta=False, smooth_w=0.5)

    torch.manual_seed(42)
    loss_off = m_off.compute_flow_loss(h, tgt, mask, current_state=state)
    torch.manual_seed(42)
    loss_delta = m_delta.compute_flow_loss(h, tgt, mask, current_state=state)
    torch.manual_seed(42)
    loss_smooth = m_smooth.compute_flow_loss(h, tgt, mask, current_state=state)

    assert float(loss_delta) < float(loss_off)
    assert float(loss_smooth) > float(loss_off)

    torch.manual_seed(7)
    s_off = m_off.sample_actions(h, current_state=state)
    torch.manual_seed(7)
    s_delta = m_delta.sample_actions(h, current_state=state)
    assert torch.allclose(s_delta - s_off, state.unsqueeze(1), atol=1e-5)
