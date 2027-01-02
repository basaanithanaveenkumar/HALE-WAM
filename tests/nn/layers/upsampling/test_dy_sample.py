"""Unit tests for DySample learnable dynamic upsampling layer."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS
from Navik_VLA.nn.layers.upsampling.dy_sample import DySample


def _perturb_zero_params(layer: DySample, std: float = 0.05) -> None:
    """Break zero-initialization symmetry so offsets and gradients are active."""
    with torch.no_grad():
        for param in layer.parameters():
            if param.abs().sum().item() == 0.0:
                param.normal_(mean=0.0, std=std)


def _snapshot_stats(layer: DySample) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clone the cached DySample diagnostic scalar tensors."""
    return (
        layer.last_offset_norm.detach().clone(),
        layer.last_offset_std.detach().clone(),
        layer.last_scope_mean.detach().clone(),
    )


def test_dy_sample_registered_in_layers_only() -> None:
    """Req 1: DySample must be registered as 'dy_sample' exclusively in LAYERS."""
    assert "dy_sample" in LAYERS
    assert LAYERS.get("dy_sample") is DySample
    assert "dy_sample" not in BLOCKS
    assert "dy_sample" not in MODELS


@pytest.mark.parametrize(
    ("in_channels", "scale", "groups", "reason"),
    [
        (0, 2, 1, "in_channels <= 0"),
        (-4, 2, 2, "in_channels <= 0"),
        (8, 0, 4, "scale < 1"),
        (8, -2, 4, "scale < 1"),
        (8, 2, 0, "groups < 1"),
        (8, 2, -1, "groups < 1"),
        (6, 2, 4, "in_channels % groups != 0"),
        (5, 2, 2, "in_channels % groups != 0"),
    ],
)
def test_dy_sample_invalid_constructor_args_raise_value_error(
    in_channels: int,
    scale: int,
    groups: int,
    reason: str,
) -> None:
    """Req 1: Invalid channel, scale, or group counts must raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        DySample(in_channels=in_channels, scale=scale, groups=groups)


@pytest.mark.parametrize(
    ("batch", "channels", "height", "width", "scale", "groups", "size"),
    [
        (2, 8, 4, 4, 2, 4, None),
        (2, 8, 3, 5, 4, 2, None),
        (1, 4, 1, 1, 2, 1, None),
        (2, 4, 4, 4, 1, 4, None),
        (2, 8, 4, 4, 2, 4, (11, 13)),
        (2, 8, 6, 5, 2, 4, (6, 5)),
        (1, 8, 6, 6, 2, 2, (2, 3)),
    ],
)
def test_dy_sample_output_shape_default_and_explicit_size(
    batch: int,
    channels: int,
    height: int,
    width: int,
    scale: int,
    groups: int,
    size: tuple[int, int] | None,
) -> None:
    """Req 1: forward maps (B, C, H, W) to (B, C, H*scale, W*scale) or explicit size."""
    torch.manual_seed(0)
    layer = DySample(in_channels=channels, scale=scale, groups=groups)
    features = torch.randn(batch, channels, height, width)

    out = layer(features, size=size)

    expected_h, expected_w = size if size is not None else (height * scale, width * scale)
    assert out.shape == (batch, channels, expected_h, expected_w)
    assert out.dtype == features.dtype
    assert torch.isfinite(out).all()


def test_dy_sample_zero_init_smooth_near_identity() -> None:
    """Req 1: Zero-initialized offset/scope projections start smooth and near-identity."""
    torch.manual_seed(1)

    const_val = 2.75
    layer_scale2 = DySample(in_channels=8, scale=2, groups=4, scope_init=0.25)
    constant = torch.full((2, 8, 4, 5), const_val)
    const_out = layer_scale2(constant)
    torch.testing.assert_close(
        const_out,
        torch.full((2, 8, 8, 10), const_val),
        atol=1e-5,
        rtol=1e-5,
    )

    smooth = torch.randn(2, 8, 4, 5)
    smooth_out = layer_scale2(smooth)
    expected_bilinear = F.interpolate(smooth, scale_factor=2, mode="bilinear", align_corners=False)
    torch.testing.assert_close(smooth_out, expected_bilinear, atol=1e-4, rtol=1e-4)

    explicit_out = layer_scale2(smooth, size=(7, 9))
    expected_explicit = F.interpolate(smooth, size=(7, 9), mode="bilinear", align_corners=False)
    torch.testing.assert_close(explicit_out, expected_explicit, atol=1e-4, rtol=1e-4)

    layer_scale1 = DySample(in_channels=8, scale=1, groups=4, scope_init=0.25)
    torch.testing.assert_close(layer_scale1(smooth), smooth, atol=1e-5, rtol=1e-5)

    for stat in (
        layer_scale2.last_offset_norm,
        layer_scale2.last_offset_std,
        layer_scale2.last_scope_mean,
    ):
        assert isinstance(stat, torch.Tensor)
        assert stat.ndim == 0
        assert not stat.requires_grad
        assert torch.isfinite(stat)

    torch.testing.assert_close(layer_scale2.last_offset_norm, torch.tensor(0.0), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(layer_scale2.last_offset_std, torch.tensor(0.0), atol=1e-6, rtol=0.0)


def test_dy_sample_stats_reflect_nonzero_offsets() -> None:
    """Req 1: Cached offset stats are detached finite scalars and become positive once offsets move."""
    torch.manual_seed(2)
    layer = DySample(in_channels=8, scale=2, groups=4, scope_init=0.25)
    _perturb_zero_params(layer, std=0.1)

    features = torch.randn(2, 8, 4, 4)
    _ = layer(features)

    for stat in (layer.last_offset_norm, layer.last_offset_std, layer.last_scope_mean):
        assert isinstance(stat, torch.Tensor)
        assert stat.ndim == 0
        assert not stat.requires_grad
        assert torch.isfinite(stat)

    assert layer.last_offset_norm.item() > 0.0
    assert layer.last_offset_std.item() > 0.0


def test_dy_sample_gradient_flow() -> None:
    """Req 1: Gradients flow through DySample inputs and parameters."""
    torch.manual_seed(3)
    layer = DySample(in_channels=8, scale=2, groups=4, scope_init=0.25)
    features = torch.randn(2, 8, 4, 4, requires_grad=True)
    target = torch.randn(2, 8, 8, 8)

    out_init = layer(features)
    loss_init = F.mse_loss(out_init, target)
    loss_init.backward()

    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert features.grad.abs().sum().item() > 0.0
    params = list(layer.parameters())
    assert params, "DySample must expose learnable parameters"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in params)

    layer.zero_grad(set_to_none=True)
    features.grad = None
    _perturb_zero_params(layer, std=0.05)

    out_active = layer(features)
    loss_active = F.mse_loss(out_active, target)
    loss_active.backward()

    assert features.grad is not None and torch.isfinite(features.grad).all()
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"zero grad for {name}"


def test_dy_sample_determinism() -> None:
    """Req 1: Repeated calls with identical weights and inputs are bitwise deterministic."""
    torch.manual_seed(4)
    layer = DySample(in_channels=8, scale=2, groups=4)
    _perturb_zero_params(layer, std=0.05)
    features = torch.randn(2, 8, 4, 4)

    out_first = layer(features)
    out_second = layer(features)
    assert torch.equal(out_first, out_second)


def test_dy_sample_jvp_compatible_and_does_not_mutate_stats() -> None:
    """Req 1: torch.func.jvp runs cleanly and must not mutate cached offset/scope stats."""
    torch.manual_seed(5)
    layer = DySample(in_channels=8, scale=2, groups=4, scope_init=0.25)
    _perturb_zero_params(layer, std=0.05)

    base_features = torch.randn(2, 8, 4, 4)
    _ = layer(base_features)
    stats_before = _snapshot_stats(layer)

    jvp_features = torch.randn(2, 8, 4, 4) * 3.0 + 1.5
    tangent = torch.randn_like(jvp_features)

    primal, jvp_out = torch.func.jvp(lambda x: layer(x), (jvp_features,), (tangent,))
    assert primal.shape == (2, 8, 8, 8)
    assert jvp_out.shape == (2, 8, 8, 8)
    assert torch.isfinite(primal).all()
    assert torch.isfinite(jvp_out).all()
    assert jvp_out.abs().sum().item() > 0.0

    stats_after = _snapshot_stats(layer)
    for before, after in zip(stats_before, stats_after, strict=True):
        assert torch.equal(before, after)

    primal_sized, jvp_sized = torch.func.jvp(
        lambda x: layer(x, size=(7, 9)),
        (jvp_features,),
        (tangent,),
    )
    assert primal_sized.shape == (2, 8, 7, 9)
    assert jvp_sized.shape == (2, 8, 7, 9)
    assert torch.isfinite(primal_sized).all()
    assert torch.isfinite(jvp_sized).all()
    for before, after in zip(stats_before, _snapshot_stats(layer), strict=True):
        assert torch.equal(before, after)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dy_sample_supports_float32_and_bfloat16(dtype: torch.dtype) -> None:
    """Req 1: DySample forward, backward, and jvp support both float32 and bfloat16."""
    torch.manual_seed(6)
    layer = DySample(in_channels=8, scale=2, groups=4, scope_init=0.25).to(dtype=dtype)
    _perturb_zero_params(layer, std=0.05)

    features = torch.randn(2, 8, 4, 4, dtype=dtype, requires_grad=True)
    out = layer(features)
    assert out.shape == (2, 8, 8, 8)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()

    stats_before = _snapshot_stats(layer)
    tangent = torch.randn(2, 8, 4, 4, dtype=dtype)
    primal, jvp_out = torch.func.jvp(lambda x: layer(x), (features.detach(),), (tangent,))
    assert primal.dtype == dtype
    assert jvp_out.dtype == dtype
    assert torch.isfinite(primal).all()
    assert torch.isfinite(jvp_out).all()
    for before, after in zip(stats_before, _snapshot_stats(layer), strict=True):
        assert torch.equal(before, after)


def test_dy_sample_lp_subpixel_offsets_diverge_from_bilinear() -> None:
    """Req 2 (ICCV 2023 lp): Distinct zero-mean sub-pixel offsets diverge from bilinear upsampling."""
    torch.manual_seed(7)
    layer = DySample(in_channels=4, scale=2, groups=1, scope_init=0.25)
    assert layer.offset_proj.weight.shape[0] == 2 * 1 * 4
    assert DySample(in_channels=8, scale=2, groups=4).offset_proj.weight.shape[0] == 2 * 4 * 4

    with torch.no_grad():
        layer.offset_proj.weight.zero_()
        layer.scope_proj.weight.zero_()
        layer.scope_proj.bias.zero_()
        # Zero-mean [+1, -1, +1, -1] horizontal offsets across the s^2=4 sub-pixel slots.
        layer.offset_proj.bias.copy_(torch.tensor([1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]))

    ramp = torch.arange(6, dtype=torch.float32).view(1, 1, 1, 6).expand(1, 4, 4, 6).contiguous()
    out = layer(ramp)
    bilinear = F.interpolate(ramp, scale_factor=2, mode="bilinear", align_corners=False)

    assert out.shape == bilinear.shape
    assert (out - bilinear).abs().max().item() > 0.05


def test_dy_sample_lp_subpixel_offset_gradients_diverge() -> None:
    """Req 2 (ICCV 2023 lp): offset_proj.weight.grad diverges across the s^2 sub-pixel slots."""
    torch.manual_seed(8)
    layer = DySample(in_channels=4, scale=2, groups=1, scope_init=0.25)
    features = torch.randn(2, 4, 4, 4)
    target = torch.randn(2, 4, 8, 8) * 0.25
    target[:, :, 0::2, 0::2] += 2.0
    target[:, :, 0::2, 1::2] -= 2.0
    target[:, :, 1::2, 0::2] += 1.0
    target[:, :, 1::2, 1::2] -= 1.0

    out = layer(features)
    F.mse_loss(out, target).backward()

    grad = layer.offset_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    dx_grad = grad[:4].flatten(1)
    assert dx_grad.shape[0] == 4
    assert not torch.allclose(dx_grad[0], dx_grad[1])
    assert (dx_grad - dx_grad.mean(dim=0, keepdim=True)).abs().max().item() > 1e-6


def test_dy_sample_hand_worked_one_pixel_horizontal_shift() -> None:
    """Req 2 (ICCV 2023 lp): dx=+4.0 with scope=0.25 shifts sampling by exactly +1.0 pixel right."""
    layer = DySample(in_channels=1, scale=1, groups=1, scope_init=0.25)
    with torch.no_grad():
        layer.offset_proj.weight.zero_()
        layer.scope_proj.weight.zero_()
        layer.scope_proj.bias.zero_()
        layer.offset_proj.bias.copy_(torch.tensor([4.0, 0.0]))

    ramp = torch.arange(6, dtype=torch.float32).view(1, 1, 1, 6).expand(1, 1, 4, 6).contiguous()
    out = layer(ramp)

    assert out.shape == ramp.shape
    torch.testing.assert_close(out[:, :, :, :-1], ramp[:, :, :, 1:], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out[:, :, :, -1], ramp[:, :, :, -1], atol=1e-4, rtol=1e-4)
