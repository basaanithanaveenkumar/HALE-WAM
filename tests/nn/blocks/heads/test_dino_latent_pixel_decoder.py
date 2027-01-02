"""Unit and integration tests for DinoLatentPixelDecoder."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from loguru import logger
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.blocks.conv.residual_conv_block import ResidualConvBlock
from Navik_VLA.nn.blocks.heads.dino_latent_pixel_decoder import DinoLatentPixelDecoder
from Navik_VLA.nn.layers.upsampling.dy_sample import DySample
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Navik_VLA.training.training_logger import TrainingLogger


def _head_convs_for_slices(
    decoder: nn.Module,
    modality_slices: dict[str, tuple[int, int]],
) -> dict[str, nn.Conv2d]:
    """Locate decoupled 3x3 output head Conv2d layers matching each modality slice width."""
    convs_3x3 = [
        m for m in decoder.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)
    ]
    found: dict[str, nn.Conv2d] = {}
    for name, (start, end) in modality_slices.items():
        width = end - start
        matches = [c for c in convs_3x3 if c.out_channels == width]
        assert len(matches) == 1, f"expected 1 3x3 head conv with out_channels={width} for {name}"
        found[name] = matches[0]
    return found


def _snapshot_dysample_stats(
    module: nn.Module,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Snapshot cached stats from every DySample submodule inside module."""
    return [
        (
            m.last_offset_norm.detach().clone(),
            m.last_offset_std.detach().clone(),
            m.last_scope_mean.detach().clone(),
        )
        for m in module.modules()
        if isinstance(m, DySample)
    ]


def _make_dino_latent_config() -> NavikVLMConfig:
    """Build a minimal NavikVLMConfig using dino_latent_decoder and MeanFlow JVP."""
    return NavikVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_max_resolution=32,
        dit_num_sample_steps=2,
        dit_decoder_type="dino_latent_decoder",
        dit_upsampler="dysample",
        dit_spatial_highway_channels=3,
        world_model_targets=("rgb", "depth", "dino"),
        dino_pretrained=False,
        dino_loss_weight=0.5,
        geometry_loss_weight=1.0,
        meanflow_ratio=1.0,
    )


def test_dino_latent_pixel_decoder_default_bilinear_checkpoint_compat() -> None:
    """Req 1: Default upsampler='bilinear' preserves legacy state_dict keys with no upsample1.* keys."""
    torch.manual_seed(29)
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.1,
    )
    keys = set(decoder.state_dict().keys())
    assert "stage1.0.weight" in keys
    assert "stage1.1.weight" in keys
    assert not any(k.startswith("upsample1.") for k in keys)
    assert not any(isinstance(m, DySample) for m in decoder.modules())

    out = decoder(torch.randn(2, 32, 4, 4), height=32, width=32, present_frame=torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 4, 32, 32)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("upsampler", ["bicubic", ""])
def test_dino_latent_pixel_decoder_invalid_upsampler_raises_value_error(upsampler: str) -> None:
    """Req 1: Invalid upsampler choice must raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        DinoLatentPixelDecoder(
            dino_dim=32,
            out_channels=4,
            highway_channels=3,
            upsampler=upsampler,
        )


def test_dino_latent_pixel_decoder_uses_dysample_and_residual_conv_without_bilinear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 3 & 4: upsample1..4 are DySample stages; no bilinear call when present_frame is None or same size."""
    torch.manual_seed(30)
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    for stage_idx in (1, 2, 3, 4):
        assert isinstance(getattr(decoder, f"upsample{stage_idx}"), DySample)
    assert any(isinstance(m, ResidualConvBlock) for m in decoder.modules())

    orig_interpolate = F.interpolate
    bilinear_calls: list[dict[str, object]] = []

    def spy_interpolate(*args, **kwargs):
        mode = kwargs.get("mode", args[3] if len(args) > 3 else "nearest")
        if mode == "bilinear":
            bilinear_calls.append({"args": args, "kwargs": kwargs})
        return orig_interpolate(*args, **kwargs)

    monkeypatch.setattr(F, "interpolate", spy_interpolate)

    grid = torch.randn(2, 32, 4, 4)
    present_pow2 = torch.randn(2, 3, 32, 32)
    present_nonpow2 = torch.randn(2, 3, 28, 30)

    out_pow2 = decoder(grid, height=32, width=32, present_frame=present_pow2)
    out_nonpow2 = decoder(grid, height=28, width=30, present_frame=present_nonpow2)
    out_no_hw = decoder(grid, height=28, width=30, present_frame=None)

    assert out_pow2.shape == (2, 4, 32, 32)
    assert out_nonpow2.shape == (2, 4, 28, 30)
    assert out_no_hw.shape == (2, 4, 28, 30)
    assert bilinear_calls == [], f"Unexpected bilinear interpolate calls: {bilinear_calls}"

    # Mismatched present_frame spatial size is allowed and resized via bilinear RGB skip.
    out_resized_hw = decoder(grid, height=32, width=32, present_frame=torch.randn(2, 3, 16, 16))
    assert out_resized_hw.shape == (2, 4, 32, 32)
    assert torch.isfinite(out_resized_hw).all()


@pytest.mark.parametrize(
    ("batch", "gh", "gw", "height", "width", "modality_slices", "out_channels", "use_present"),
    [
        (2, 4, 4, 32, 32, None, 3, False),
        (2, 4, 4, 32, 32, {"rgb": (0, 3), "depth": (3, 4)}, 4, True),
        (2, 2, 3, 16, 24, {"rgb": (0, 3), "depth": (3, 4), "flow": (4, 6)}, 6, True),
        (2, 2, 3, 17, 23, {"rgb": (0, 3), "depth": (3, 4)}, 4, False),
        (1, 4, 4, 4, 4, {"depth": (0, 1)}, 1, True),
    ],
)
def test_dino_latent_pixel_decoder_output_shapes_and_edge_cases(
    batch: int,
    gh: int,
    gw: int,
    height: int,
    width: int,
    modality_slices: dict[str, tuple[int, int]] | None,
    out_channels: int,
    use_present: bool,
) -> None:
    """Req 4: forward maps (B, dino_dim, H_g, W_g) to (B, out_channels, height, width)."""
    torch.manual_seed(31)
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=out_channels,
        modality_slices=modality_slices,
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    grid = torch.randn(batch, 32, gh, gw)
    present = torch.randn(batch, 3, height, width) if use_present else None

    out = decoder(grid, height=height, width=width, present_frame=present)
    assert out.shape == (batch, out_channels, height, width)
    assert torch.isfinite(out).all()


def test_dino_latent_pixel_decoder_gated_spatial_highway_skip() -> None:
    """Req 4: highway_gate_init=0 blocks present_frame; nonzero gate propagates present_frame."""
    torch.manual_seed(32)
    grid = torch.randn(2, 32, 4, 4)
    present_a = torch.randn(2, 3, 32, 32)
    present_b = torch.randn(2, 3, 32, 32) * 2.0 + 1.0

    closed_decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.0,
        upsampler="dysample",
    )
    out_none = closed_decoder(grid, height=32, width=32, present_frame=None)
    out_with_hw = closed_decoder(grid, height=32, width=32, present_frame=present_a)
    torch.testing.assert_close(out_none, out_with_hw, atol=1e-6, rtol=1e-6)

    open_decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    out_a = open_decoder(grid, height=32, width=32, present_frame=present_a)
    out_b = open_decoder(grid, height=32, width=32, present_frame=present_b)
    assert not torch.allclose(out_a, out_b)


def test_dino_latent_pixel_decoder_decoupled_modality_heads() -> None:
    """Req 4: Perturbing one modality's 3x3 head affects only that modality's output slice."""
    torch.manual_seed(33)
    slices = {"rgb": (0, 3), "depth": (3, 4), "flow": (4, 6)}
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=6,
        modality_slices=slices,
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    grid = torch.randn(2, 32, 4, 4)
    present = torch.randn(2, 3, 32, 32)
    base_out = decoder(grid, height=32, width=32, present_frame=present).detach().clone()

    heads = _head_convs_for_slices(decoder, slices)
    with torch.no_grad():
        heads["depth"].weight.add_(0.1)
        if heads["depth"].bias is not None:
            heads["depth"].bias.add_(0.2)

    perturbed_out = decoder(grid, height=32, width=32, present_frame=present)
    assert not torch.allclose(perturbed_out[:, 3:4], base_out[:, 3:4])
    assert torch.equal(perturbed_out[:, 0:3], base_out[:, 0:3])
    assert torch.equal(perturbed_out[:, 4:6], base_out[:, 4:6])


def test_dino_latent_pixel_decoder_gradient_flow() -> None:
    """Req 4: Gradients flow to dino_grid, present_frame, DySample, ResidualConvBlock, and heads."""
    torch.manual_seed(34)
    slices = {"rgb": (0, 3), "depth": (3, 4)}
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices=slices,
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    grid = torch.randn(2, 32, 4, 4, requires_grad=True)
    present = torch.randn(2, 3, 32, 32, requires_grad=True)

    out = decoder(grid, height=32, width=32, present_frame=present)
    F.mse_loss(out, torch.randn_like(out)).backward()

    assert grid.grad is not None and torch.isfinite(grid.grad).all()
    assert grid.grad.abs().sum().item() > 0.0
    assert present.grad is not None and torch.isfinite(present.grad).all()
    assert present.grad.abs().sum().item() > 0.0
    for name, param in decoder.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"


def test_dino_latent_pixel_decoder_determinism() -> None:
    """Req 4: Repeated calls with identical weights and inputs are bitwise deterministic."""
    torch.manual_seed(35)
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    grid = torch.randn(2, 32, 4, 4)
    present = torch.randn(2, 3, 32, 32)
    assert torch.equal(
        decoder(grid, height=32, width=32, present_frame=None),
        decoder(grid, height=32, width=32, present_frame=None),
    )
    assert torch.equal(
        decoder(grid, height=32, width=32, present_frame=present),
        decoder(grid, height=32, width=32, present_frame=present),
    )


def test_dino_latent_pixel_decoder_jvp_and_dysample_stats_preserved() -> None:
    """Req 1 & 4: torch.func.jvp runs cleanly with and without present_frame without mutating DySample stats."""
    torch.manual_seed(36)
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    )
    with torch.no_grad():
        for m in decoder.modules():
            if isinstance(m, DySample):
                for p in m.parameters():
                    if p.abs().sum().item() == 0.0:
                        p.normal_(mean=0.0, std=0.05)

    base_grid = torch.randn(2, 32, 4, 4)
    base_present = torch.randn(2, 3, 32, 32)
    _ = decoder(base_grid, height=32, width=32, present_frame=base_present)
    stats_before = _snapshot_dysample_stats(decoder)
    assert stats_before
    for norm, std, scope in stats_before:
        for stat in (norm, std, scope):
            assert stat.ndim == 0 and not stat.requires_grad and torch.isfinite(stat)

    jvp_grid = torch.randn(2, 32, 4, 4) * 2.0 - 1.0
    jvp_present = torch.randn(2, 3, 32, 32) * 2.0 + 0.5
    grid_tan = torch.randn_like(jvp_grid)
    present_tan = torch.randn_like(jvp_present)

    primal_no_hw, tan_no_hw = torch.func.jvp(
        lambda g: decoder(g, height=32, width=32, present_frame=None),
        (jvp_grid,),
        (grid_tan,),
    )
    assert primal_no_hw.shape == (2, 4, 32, 32)
    assert tan_no_hw.shape == (2, 4, 32, 32)
    assert torch.isfinite(primal_no_hw).all() and torch.isfinite(tan_no_hw).all()
    assert tan_no_hw.abs().sum().item() > 0.0

    primal_hw, tan_hw = torch.func.jvp(
        lambda g, p: decoder(g, height=32, width=32, present_frame=p),
        (jvp_grid, jvp_present),
        (grid_tan, present_tan),
    )
    assert primal_hw.shape == (2, 4, 32, 32)
    assert tan_hw.shape == (2, 4, 32, 32)
    assert torch.isfinite(primal_hw).all() and torch.isfinite(tan_hw).all()
    assert tan_hw.abs().sum().item() > 0.0

    for before_tuple, after_tuple in zip(stats_before, _snapshot_dysample_stats(decoder), strict=True):
        for before, after in zip(before_tuple, after_tuple, strict=True):
            assert torch.equal(before, after)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dino_latent_pixel_decoder_supports_float32_and_bfloat16(dtype: torch.dtype) -> None:
    """Req 1 & 4: DinoLatentPixelDecoder forward and backward support float32 and bfloat16."""
    torch.manual_seed(37)
    decoder = DinoLatentPixelDecoder(
        dino_dim=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        highway_channels=3,
        highway_gate_init=0.1,
        upsampler="dysample",
    ).to(dtype=dtype)
    grid = torch.randn(2, 32, 4, 4, dtype=dtype, requires_grad=True)
    present = torch.randn(2, 3, 32, 32, dtype=dtype, requires_grad=True)

    out = decoder(grid, height=32, width=32, present_frame=present)
    assert out.shape == (2, 4, 32, 32)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all()
    assert present.grad is not None and torch.isfinite(present.grad).all()


def test_rgb_frame_predictor_dino_latent_loss_sampling_and_dysample_metrics() -> None:
    """Req 5: RGBFramePredictor with dino_latent_decoder runs MeanFlow JVP, backprop, sampling, and dysample/* metrics."""
    torch.manual_seed(38)
    predictor = RGBFramePredictor(_make_dino_latent_config(), num_predict_frames=2)

    batch_size, num_frames, height, width = 2, 2, 32, 32
    future_rgb = torch.randn(batch_size, num_frames, 3, height, width)
    future_geom = torch.randn(batch_size, num_frames, 1, height, width)
    geom_valid = torch.ones(batch_size, num_frames, 1, height, width, dtype=torch.float32)
    present_frame = torch.randn(batch_size, 3, height, width)
    text_emb = torch.randn(batch_size, 4, 64)

    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=text_emb,
        num_frames=num_frames,
        future_geometry=future_geom,
        geometry_valid=geom_valid,
        present_frame=present_frame,
    )
    assert isinstance(metrics, dict)
    for key in ("loss_rgb_total", "loss_rgb", "loss_dino", "loss_depth"):
        assert key in metrics, f"missing key {key}"
        assert torch.isfinite(metrics[key]), f"non-finite {key}"

    for key in ("dysample/offset_norm", "dysample/offset_std", "dysample/scope_mean"):
        assert key in metrics, f"missing dysample metric {key}"
        val = metrics[key]
        assert isinstance(val, torch.Tensor)
        assert val.ndim == 0
        assert not val.requires_grad
        assert torch.isfinite(val)

    metrics["loss_rgb_total"].backward()
    assert predictor.dit_rgb.patch_embed.weight.grad is not None
    assert predictor.dino_pixel_decoder is not None
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in predictor.dino_pixel_decoder.parameters()
    )

    with torch.no_grad():
        sampled = predictor.predict_future_frames(
            height,
            width,
            text_emb,
            num_frames=num_frames,
            num_steps=2,
            present_frame=present_frame,
        )
        assert sampled.shape == (batch_size, num_frames, 4, height, width)
        assert torch.isfinite(sampled).all()

        multi = predictor.predict_n_future_frames(
            height,
            width,
            text_emb,
            n_hypotheses=2,
            num_frames=num_frames,
            num_steps=2,
            present_frame=present_frame,
        )
        assert multi["frames"].shape == (batch_size, 2, num_frames, 4, height, width)
        assert torch.isfinite(multi["frames"]).all()


def test_training_logger_logs_dino_dysample_scalars(tmp_path: Path) -> None:
    """Req 5: TrainingLogger.step() logs dino_latent_decoder dysample/* scalars to TensorBoard and loguru."""
    torch.manual_seed(39)
    predictor = RGBFramePredictor(_make_dino_latent_config(), num_predict_frames=2)
    metrics = predictor.compute_loss(
        future_rgb=torch.randn(2, 2, 3, 32, 32),
        text_emb=torch.randn(2, 4, 64),
        num_frames=2,
        future_geometry=torch.randn(2, 2, 1, 32, 32),
        geometry_valid=torch.ones(2, 2, 1, 32, 32),
        present_frame=torch.randn(2, 3, 32, 32),
    )

    tb_dir = tmp_path / "tb_dino_dysample"
    args = SimpleNamespace(
        log_every=1,
        tb_image_every=0,
        tb_tpv_diagnostics=False,
        tensorboard_dir=str(tb_dir),
        tb_run_name="run_dino_dysample",
    )
    messages: list[str] = []
    sink = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
    try:
        tlog = TrainingLogger(args, is_main=True)
        out = SimpleNamespace(lang=1.0, act=0.5, vis=1.5, total=3.0, vis_sub=metrics)
        tlog.step(1, 1, 10, 1, out, 1e-4, torch.zeros(1, 1, 3, 8, 8))
        tlog.close()
    finally:
        logger.remove(sink)

    joined = "\n".join(messages)
    assert "offset_norm" in joined
    assert "offset_std" in joined
    assert "scope_mean" in joined

    ea = EventAccumulator(str(tb_dir / "run_dino_dysample"))
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    for key in ("dysample/offset_norm", "dysample/offset_std", "dysample/scope_mean"):
        assert key in scalar_tags, f"missing TensorBoard scalar {key} in {sorted(scalar_tags)}"
