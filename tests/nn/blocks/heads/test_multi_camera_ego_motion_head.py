"""Unit tests for MultiCameraEgoMotionHead."""

from __future__ import annotations

import pytest
import torch

from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.blocks.heads.multi_camera_ego_motion_head import MultiCameraEgoMotionHead


def test_multi_camera_ego_motion_head_registered() -> None:
    assert "multi_camera_ego_motion_head" in BLOCKS
    assert BLOCKS.get("multi_camera_ego_motion_head") is MultiCameraEgoMotionHead


def test_multi_camera_ego_motion_head_invalid_num_cameras() -> None:
    with pytest.raises(ValueError, match="num_cameras must be >= 1"):
        MultiCameraEgoMotionHead(in_dim=32, num_cameras=0)


def test_multi_camera_ego_motion_head_shapes_and_distinct_cameras() -> None:
    head = MultiCameraEgoMotionHead(in_dim=32, num_cameras=3, hidden_dim=64)
    cond = torch.randn(4, 32)
    out = head(cond)
    assert out.shape == (4, 3, 6)
    assert not torch.allclose(out[:, 0], out[:, 1])
    assert not torch.allclose(out[:, 1], out[:, 2])

    subset = head(cond, camera_ids=torch.tensor([0, 2]))
    assert subset.shape == (4, 2, 6)
    assert torch.allclose(subset[:, 0], out[:, 0])
    assert torch.allclose(subset[:, 1], out[:, 2])


def test_multi_camera_ego_motion_head_to_se3_and_gradients() -> None:
    head = MultiCameraEgoMotionHead(in_dim=32, num_cameras=3, hidden_dim=64)
    cond = torch.randn(2, 32, requires_grad=True)
    pose_6d = head(cond)
    se3 = head.to_se3(pose_6d)
    assert se3.shape == (2, 3, 4, 4)

    loss = pose_6d.pow(2).sum()
    loss.backward()
    assert cond.grad is not None
    assert head.camera_embeddings.weight.grad is not None
    assert head.output_projection.weight.grad is not None
