"""Unit tests for all Halos-lift 2D -> 3D/BEV lifting techniques in HALE-WAM."""

from __future__ import annotations

import pytest
import torch

from Navik_VLA.nn.blocks.lifting import LIFTING_TECHNIQUES, SpatialLifter


@pytest.mark.parametrize("lifting_type", [name for name in LIFTING_TECHNIQUES if name != "none"])
def test_spatial_lifter_all_techniques(lifting_type: str) -> None:
    """Every registered Halos-lift technique lifts 2D maps to BEV tokens + finite metrics."""
    lifter = SpatialLifter(
        lifting_type=lifting_type,
        in_channels=64,
        out_channels=64,
        image_size=(224, 224),
        feature_size=(7, 7),
        num_cameras=1,
        lift_channels=32,
        resolution=(6, 6, 2),
        num_layers=1,
        num_heads=4,
        depth_bins=8,
    )
    feats = torch.randn(2, 1, 64, 7, 7)
    out = lifter(feats)
    assert out.tokens.shape == (2, 36, 64)
    assert out.bev_map.shape == (2, 64, 6, 6)
    assert out.metrics
    for key, val in out.metrics.items():
        assert key.startswith("lifting/")
        assert torch.isfinite(val), f"{key} is not finite for {lifting_type}"


def test_tpvformer_triplanes_emit_all_planes_and_per_plane_metrics() -> None:
    """TPVFormer with output_triplanes=True emits xy+xz+yz tokens and per-plane metrics."""
    lifter = SpatialLifter(
        lifting_type="tpvformer",
        in_channels=64,
        out_channels=64,
        image_size=(224, 224),
        feature_size=(7, 7),
        num_cameras=1,
        lift_channels=32,
        resolution=(6, 6, 2),
        num_layers=1,
        num_heads=4,
        depth_bins=8,
        output_triplanes=True,
    )
    assert lifter.triplane_mode is True
    assert lifter.num_tokens == 6 * 6 + 6 * 2 + 6 * 2
    out = lifter(torch.randn(2, 1, 64, 7, 7))
    assert out.tokens.shape == (2, 60, 64)
    assert out.planes is not None
    assert set(out.planes.keys()) == {"xy", "xz", "yz"}
    assert out.plane_tokens["xy"].shape == (2, 36, 64)
    assert out.plane_tokens["xz"].shape == (2, 12, 64)
    assert out.plane_tokens["yz"].shape == (2, 12, 64)
    for prefix in ("lifting/xy_", "lifting/xz_", "lifting/yz_", "lifting/inter_plane_cosine_sim"):
        assert any(k.startswith(prefix) for k in out.metrics), f"missing {prefix}"
