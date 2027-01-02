"""Unit tests for NavikVLATrainingStep._consistency action slicing and skip guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from Navik_VLA.training.training_step.navik_vla_training_step import (
    NavikVLATrainingStep,
)


class _FakeConsistency(nn.Module):
    """Minimal consistency module that records the action tensor passed to forward."""

    def __init__(self, expected_j: int) -> None:
        super().__init__()
        self.register_buffer("action_std", torch.ones(expected_j, dtype=torch.float32))
        self.recorded_actions: torch.Tensor | None = None
        self.call_count: int = 0

    def forward(self, *args, **kwargs) -> tuple[torch.Tensor, dict]:
        self.call_count += 1
        if "actions" in kwargs:
            self.recorded_actions = kwargs["actions"]
        else:
            for arg in args:
                if isinstance(arg, torch.Tensor) and arg.ndim == 3:
                    self.recorded_actions = arg
                    break
        loss = torch.tensor(0.25, dtype=torch.float32)
        return loss, {"consistency": loss}


def _make_step(expected_j: int) -> tuple[NavikVLATrainingStep, _FakeConsistency]:
    """Build a NavikVLATrainingStep with lightweight fake model and consistency."""
    model = SimpleNamespace(
        config=SimpleNamespace(world_model_num_cameras=1, num_cameras=1),
    )
    consistency = _FakeConsistency(expected_j=expected_j)
    step = NavikVLATrainingStep(model=model, consistency=consistency)
    return step, consistency


def _make_inputs(
    *,
    batch_size: int = 2,
    chunk: int = 4,
    action_dim: int = 70,
    joint_dim: int = 16,
) -> tuple[dict, dict, tuple[torch.Tensor, torch.Tensor]]:
    """Create minimal synthetic batch, vis_sub, and action_estimate inputs."""
    num_steps = 2
    height, width = 4, 4
    batch = {
        "images": torch.zeros(
            batch_size, 1, 3, height, width, dtype=torch.float32
        ),
        "depth_now": torch.zeros(
            batch_size, 1, 1, height, width, dtype=torch.float32
        ),
        "joint_states": torch.zeros(batch_size, joint_dim, dtype=torch.float32),
        "future_geometry": torch.zeros(
            batch_size, num_steps, 1, height, width, dtype=torch.float32
        ),
        "future_valid": torch.ones(
            batch_size, num_steps, 1, 1, 1, dtype=torch.float32
        ),
    }
    vis_sub = {
        "depth_estimate": torch.zeros(
            batch_size, num_steps, 1, height, width, dtype=torch.float32
        ),
        "estimate_frames": num_steps,
        "estimate_rows": torch.arange(batch_size, dtype=torch.long),
    }
    estimate = torch.arange(
        batch_size * chunk * action_dim, dtype=torch.float32
    ).reshape(batch_size, chunk, action_dim)
    flow_time = torch.full((batch_size,), 0.5, dtype=torch.float32)
    return batch, vis_sub, (estimate, flow_time)


def test_consistency_slices_70d_to_16d_bimanual_panda() -> None:
    """70-D action estimate slices [54:70] for 16-D bimanual_panda consistency."""
    step, consistency = _make_step(expected_j=16)
    batch, vis_sub, action_estimate = _make_inputs(action_dim=70, joint_dim=16)
    estimate, _ = action_estimate

    loss, logs = step._consistency(batch, vis_sub, action_estimate)

    assert consistency.call_count == 1
    assert consistency.recorded_actions is not None
    assert consistency.recorded_actions.shape == (2, 4, 16)
    assert torch.equal(consistency.recorded_actions, estimate[:, :, 54:70])
    assert loss.item() == pytest.approx(0.25)
    assert "consistency" in logs


def test_consistency_slices_70d_to_14d_aloha() -> None:
    """70-D action estimate slices [56:70] for 14-D aloha consistency."""
    step, consistency = _make_step(expected_j=14)
    batch, vis_sub, action_estimate = _make_inputs(action_dim=70, joint_dim=14)
    estimate, _ = action_estimate

    loss, logs = step._consistency(batch, vis_sub, action_estimate)

    assert consistency.call_count == 1
    assert consistency.recorded_actions is not None
    assert consistency.recorded_actions.shape == (2, 4, 14)
    assert torch.equal(consistency.recorded_actions, estimate[:, :, 56:70])
    assert loss.item() == pytest.approx(0.25)
    assert "consistency" in logs


def test_consistency_exact_width_16d_passthrough() -> None:
    """Exact-width 16-D action estimate passes through unchanged."""
    step, consistency = _make_step(expected_j=16)
    batch, vis_sub, action_estimate = _make_inputs(action_dim=16, joint_dim=16)
    estimate, _ = action_estimate

    loss, logs = step._consistency(batch, vis_sub, action_estimate)

    assert consistency.call_count == 1
    assert consistency.recorded_actions is not None
    assert consistency.recorded_actions.shape == (2, 4, 16)
    assert torch.equal(consistency.recorded_actions, estimate)
    assert loss.item() == pytest.approx(0.25)
    assert "consistency" in logs


def test_consistency_fallback_to_start_zero_on_width_mismatch() -> None:
    """When EmbodimentSlots slice width != expected_j (e.g. 70-D -> 8-D), fall back to [0:8]."""
    step, consistency = _make_step(expected_j=8)
    batch, vis_sub, action_estimate = _make_inputs(action_dim=70, joint_dim=8)
    estimate, _ = action_estimate

    loss, logs = step._consistency(batch, vis_sub, action_estimate)

    assert consistency.call_count == 1
    assert consistency.recorded_actions is not None
    assert consistency.recorded_actions.shape == (2, 4, 8)
    assert torch.equal(consistency.recorded_actions, estimate[:, :, 0:8])
    assert loss.item() == pytest.approx(0.25)
    assert "consistency" in logs


@pytest.mark.parametrize(
    "skip_case",
    ["action_estimate_none", "missing_depth_estimate", "missing_joint_states"],
)
def test_consistency_early_skip_returns_zero_and_empty_dict(skip_case: str) -> None:
    """Early skip returns (0.0, {}) without invoking consistency."""
    step, consistency = _make_step(expected_j=16)
    batch, vis_sub, action_estimate = _make_inputs(action_dim=70, joint_dim=16)

    if skip_case == "action_estimate_none":
        action_estimate = None
    elif skip_case == "missing_depth_estimate":
        vis_sub.pop("depth_estimate")
    elif skip_case == "missing_joint_states":
        batch.pop("joint_states")

    loss, logs = step._consistency(batch, vis_sub, action_estimate)

    assert consistency.call_count == 0
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert loss.item() == pytest.approx(0.0)
    assert logs == {}
