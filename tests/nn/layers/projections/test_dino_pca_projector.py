"""Unit tests for DinoPcaProjector."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS
from Navik_VLA.nn.layers.projections.dino_pca_projector import DinoPcaProjector


def test_dino_pca_projector_registered_in_layers_only() -> None:
    """Req 2: DinoPcaProjector must be registered as 'dino_pca_projector' exclusively in LAYERS."""
    assert "dino_pca_projector" in LAYERS
    assert LAYERS.get("dino_pca_projector") is DinoPcaProjector
    assert "dino_pca_projector" not in BLOCKS
    assert "dino_pca_projector" not in MODELS


@pytest.mark.parametrize(
    ("in_dim", "out_dim", "temporal_stack"),
    [
        (0, 4, 1),
        (-8, 4, 1),
        (8, 0, 1),
        (8, -4, 1),
        (8, 12, 1),
        (8, 4, 0),
        (8, 4, -2),
    ],
)
def test_dino_pca_projector_invalid_args_raise_value_error(
    in_dim: int,
    out_dim: int,
    temporal_stack: int,
) -> None:
    """Req 2: Invalid in_dim, out_dim, out_dim > in_dim, or temporal_stack < 1 raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        DinoPcaProjector(in_dim=in_dim, out_dim=out_dim, temporal_stack=temporal_stack)


def test_dino_pca_projector_fit_orthonormal_components_and_top_variance() -> None:
    """Req 2: fit() updates registered mean and orthonormal components buffers via SVD on layer-normed features."""
    torch.manual_seed(10)
    in_dim, out_dim = 16, 4
    scales = torch.tensor([10.0, 8.0, 6.0, 4.0] + [0.1] * (in_dim - out_dim))
    features = torch.randn(256, in_dim) * scales

    projector = DinoPcaProjector(in_dim=in_dim, out_dim=out_dim, temporal_stack=1)
    buffers = dict(projector.named_buffers())
    assert "mean" in buffers and "components" in buffers
    assert projector.mean.shape == (in_dim,)
    assert projector.components.shape == (out_dim, in_dim)

    projector.fit(features)

    # Orthonormality of learned PCA components.
    gram = projector.components @ projector.components.T
    torch.testing.assert_close(gram, torch.eye(out_dim), atol=1e-4, rtol=1e-4)

    # Mean matches layer-normalized features; captured variance matches top-k eigenvalues.
    normed = F.layer_norm(features, (in_dim,))
    torch.testing.assert_close(projector.mean, normed.mean(dim=0), atol=1e-4, rtol=1e-4)

    centered = normed - normed.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
    top_eig_var = torch.linalg.eigvalsh(cov)[-out_dim:].sum()

    projected = projector(features)
    proj_centered = projected - projected.mean(dim=0, keepdim=True)
    captured_var = proj_centered.pow(2).sum() / max(projected.shape[0] - 1, 1)
    torch.testing.assert_close(captured_var, top_eig_var, atol=1e-3, rtol=1e-3)

    rand_basis, _ = torch.linalg.qr(torch.randn(in_dim, out_dim))
    rand_proj = centered @ rand_basis
    rand_var = rand_proj.pow(2).sum() / max(rand_proj.shape[0] - 1, 1)
    assert captured_var > rand_var


def test_dino_pca_projector_forward_shapes_grad_jvp_and_determinism() -> None:
    """Req 2: forward layer-normalizes and projects (..., in_dim) -> (..., out_dim) with grads and jvp."""
    torch.manual_seed(11)
    projector = DinoPcaProjector(in_dim=16, out_dim=6, temporal_stack=1)
    projector.fit(torch.randn(64, 16))

    for shape in ((8, 16), (2, 5, 16), (2, 3, 4, 16)):
        x = torch.randn(*shape)
        out = projector(x)
        assert out.shape == (*shape[:-1], 6)
        assert torch.isfinite(out).all()
        assert torch.equal(out, projector(x))

    features = torch.randn(2, 4, 16, requires_grad=True)
    projector(features).pow(2).sum().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert features.grad.abs().sum().item() > 0.0

    tangent = torch.randn(2, 4, 16)
    primal, jvp_out = torch.func.jvp(projector, (features.detach(),), (tangent,))
    assert primal.shape == (2, 4, 6)
    assert jvp_out.shape == (2, 4, 6)
    assert torch.isfinite(primal).all() and torch.isfinite(jvp_out).all()
    assert jvp_out.abs().sum().item() > 0.0


def test_dino_pca_projector_stack_temporal_packing_and_invalid_frames() -> None:
    """Req 2: stack_temporal packs temporal_stack=4 consecutive frames (4*128=512) and rejects F % k != 0."""
    torch.manual_seed(12)
    projector = DinoPcaProjector(in_dim=384, out_dim=128, temporal_stack=4)
    latents = torch.randn(2, 8, 128, 4, 4)

    stacked = projector.stack_temporal(latents)
    assert stacked.shape == (2, 2, 512, 4, 4)
    for group_idx in range(2):
        for offset in range(4):
            src = latents[:, group_idx * 4 + offset]
            dst = stacked[:, group_idx, offset * 128 : (offset + 1) * 128]
            assert torch.equal(dst, src)

    identity_stack = DinoPcaProjector(in_dim=32, out_dim=16, temporal_stack=1)
    lat_id = torch.randn(2, 5, 16, 3, 3)
    assert torch.equal(identity_stack.stack_temporal(lat_id), lat_id)

    with pytest.raises(ValueError, match=r".+"):
        projector.stack_temporal(torch.randn(2, 6, 128, 4, 4))

    projector_t3 = DinoPcaProjector(in_dim=32, out_dim=16, temporal_stack=3)
    with pytest.raises(ValueError, match=r".+"):
        projector_t3.stack_temporal(torch.randn(2, 5, 16, 3, 3))
