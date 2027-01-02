"""Unit tests for ResidualConvBlock."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS
from Navik_VLA.nn.blocks.conv.residual_conv_block import ResidualConvBlock


def test_residual_conv_block_registered_in_blocks_only() -> None:
    """Req 2: ResidualConvBlock must be registered as 'residual_conv_block' exclusively in BLOCKS."""
    assert "residual_conv_block" in BLOCKS
    assert BLOCKS.get("residual_conv_block") is ResidualConvBlock
    assert "residual_conv_block" not in LAYERS
    assert "residual_conv_block" not in MODELS


@pytest.mark.parametrize(
    ("in_channels", "out_channels"),
    [
        (0, 8),
        (-3, 8),
        (8, 0),
        (8, -3),
        (0, 0),
    ],
)
def test_residual_conv_block_invalid_channels_raise_value_error(
    in_channels: int,
    out_channels: int,
) -> None:
    """Req 2: Non-positive in_channels or out_channels must raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        ResidualConvBlock(in_channels=in_channels, out_channels=out_channels)


def test_residual_conv_block_architecture_and_shortcut_type() -> None:
    """Req 2: Uses two 3x3 convs, GroupNorm, GELU, and Identity or 1x1 shortcut."""
    same = ResidualConvBlock(in_channels=16, out_channels=16)
    same_convs_3x3 = [m for m in same.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)]
    same_convs_1x1 = [m for m in same.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1)]
    assert len(same_convs_3x3) == 2
    assert len(same_convs_1x1) == 0
    assert any(isinstance(m, nn.Identity) for m in same.modules())
    assert any(isinstance(m, nn.GroupNorm) for m in same.modules())
    assert any(isinstance(m, nn.GELU) for m in same.modules())

    diff = ResidualConvBlock(in_channels=8, out_channels=16)
    diff_convs_3x3 = [m for m in diff.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)]
    diff_convs_1x1 = [m for m in diff.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1)]
    assert len(diff_convs_3x3) == 2
    assert len(diff_convs_1x1) == 1
    assert diff_convs_1x1[0].in_channels == 8
    assert diff_convs_1x1[0].out_channels == 16
    assert any(isinstance(m, nn.GroupNorm) for m in diff.modules())
    assert any(isinstance(m, nn.GELU) for m in diff.modules())


@pytest.mark.parametrize(
    ("batch", "in_channels", "out_channels", "height", "width"),
    [
        (2, 1, 1, 4, 4),
        (2, 3, 3, 5, 7),
        (2, 3, 5, 4, 6),
        (2, 8, 8, 6, 6),
        (2, 16, 32, 4, 4),
        (2, 32, 16, 4, 4),
        (1, 8, 12, 1, 1),
    ],
)
def test_residual_conv_block_forward_shapes_and_edge_cases(
    batch: int,
    in_channels: int,
    out_channels: int,
    height: int,
    width: int,
) -> None:
    """Req 2: forward maps (B, in_channels, H, W) to (B, out_channels, H, W) across shapes."""
    torch.manual_seed(10)
    block = ResidualConvBlock(in_channels=in_channels, out_channels=out_channels)
    features = torch.randn(batch, in_channels, height, width)

    out = block(features)
    assert out.shape == (batch, out_channels, height, width)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(("in_channels", "out_channels"), [(8, 8), (8, 16)])
def test_residual_conv_block_gradient_flow_and_shortcut_path(
    in_channels: int,
    out_channels: int,
) -> None:
    """Req 2: Gradients flow to input and all parameters, including via residual shortcut alone."""
    torch.manual_seed(11)
    block = ResidualConvBlock(in_channels=in_channels, out_channels=out_channels)
    features = torch.randn(2, in_channels, 6, 6, requires_grad=True)

    out = block(features)
    out.pow(2).sum().backward()

    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert features.grad.abs().sum().item() > 0.0
    for name, param in block.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"zero grad for {name}"

    with torch.no_grad():
        for module in block.modules():
            if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
                module.weight.zero_()
                if module.bias is not None:
                    module.bias.zero_()
    block.zero_grad(set_to_none=True)
    pos_features = (torch.rand(2, in_channels, 6, 6) + 0.5).requires_grad_(True)
    shortcut_out = block(pos_features)
    shortcut_out.sum().backward()
    assert pos_features.grad is not None and torch.isfinite(pos_features.grad).all()
    assert pos_features.grad.abs().sum().item() > 0.0


def test_residual_conv_block_determinism() -> None:
    """Req 2: Repeated calls with identical weights and inputs are bitwise deterministic."""
    torch.manual_seed(12)
    block = ResidualConvBlock(in_channels=8, out_channels=12)
    features = torch.randn(2, 8, 5, 5)

    assert torch.equal(block(features), block(features))


@pytest.mark.parametrize(("in_channels", "out_channels"), [(8, 8), (8, 12)])
def test_residual_conv_block_jvp_compatible(in_channels: int, out_channels: int) -> None:
    """Req 2: ResidualConvBlock is compatible with torch.func.jvp."""
    torch.manual_seed(13)
    block = ResidualConvBlock(in_channels=in_channels, out_channels=out_channels)
    features = torch.randn(2, in_channels, 5, 5)
    tangent = torch.randn_like(features)

    primal, jvp_out = torch.func.jvp(block, (features,), (tangent,))
    assert primal.shape == (2, out_channels, 5, 5)
    assert jvp_out.shape == (2, out_channels, 5, 5)
    assert torch.isfinite(primal).all()
    assert torch.isfinite(jvp_out).all()
    assert jvp_out.abs().sum().item() > 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_residual_conv_block_supports_float32_and_bfloat16(dtype: torch.dtype) -> None:
    """Req 2: ResidualConvBlock forward and backward preserve float32 and bfloat16 dtypes."""
    torch.manual_seed(14)
    block = ResidualConvBlock(in_channels=8, out_channels=16).to(dtype=dtype)
    features = torch.randn(2, 8, 6, 6, dtype=dtype, requires_grad=True)

    out = block(features)
    assert out.shape == (2, 16, 6, 6)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
