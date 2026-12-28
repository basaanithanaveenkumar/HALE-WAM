"""Unit and integration tests for ConvPatchDecoder."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from loguru import logger
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.nn.blocks.conv.residual_conv_block import ResidualConvBlock
from Halo_VLA.nn.blocks.heads.conv_patch_decoder import ConvPatchDecoder
from Halo_VLA.nn.layers.upsampling.dy_sample import DySample
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Halo_VLA.training.training_logger import TrainingLogger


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


def _perturb_heads(decoder: nn.Module, modality_slices: dict[str, tuple[int, int]]) -> None:
    """Initialize zeroed per-modality output heads to small nonzero weights for active testing."""
    with torch.no_grad():
        for head in _head_convs_for_slices(decoder, modality_slices).values():
            head.weight.normal_(mean=0.0, std=0.05)
            if head.bias is not None:
                head.bias.normal_(mean=0.0, std=0.01)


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


def _make_conv_decoder_config() -> HaloVLMConfig:
    """Build a minimal HaloVLMConfig using conv_decoder and MeanFlow JVP."""
    return HaloVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_max_resolution=32,
        dit_num_sample_steps=2,
        dit_decoder_type="conv_decoder",
        dit_upsampler="dysample",
        world_model_targets=("rgb", "depth"),
        geometry_loss_weight=1.0,
        meanflow_ratio=1.0,
    )


def test_conv_patch_decoder_default_bilinear_checkpoint_compat() -> None:
    """Req 1: Default upsampler='bilinear' preserves legacy state_dict keys with no upsample1.* keys."""
    torch.manual_seed(19)
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        base_channels=32,
    )
    keys = set(decoder.state_dict().keys())
    assert "stage1.0.weight" in keys
    assert "stage1.1.weight" in keys
    assert not any(k.startswith("upsample1.") for k in keys)
    assert not any(isinstance(m, DySample) for m in decoder.modules())

    out = decoder(torch.randn(2, 16, 32), rows=4, cols=4, height=32, width=32)
    assert out.shape == (2, 4, 32, 32)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("upsampler", ["bicubic", ""])
def test_conv_patch_decoder_invalid_upsampler_raises_value_error(upsampler: str) -> None:
    """Req 1: Invalid upsampler choice must raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        ConvPatchDecoder(hidden_size=32, out_channels=4, base_channels=32, upsampler=upsampler)


@pytest.mark.parametrize("base_channels", [0, -16])
def test_conv_patch_decoder_invalid_base_channels_raises_value_error(base_channels: int) -> None:
    """Req 1: Non-positive base_channels must raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        ConvPatchDecoder(hidden_size=32, out_channels=4, base_channels=base_channels)


def test_conv_patch_decoder_uses_dysample_and_residual_conv_without_bilinear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req 3: Uses DySample + ResidualConvBlock instead of F.interpolate(mode='bilinear')."""
    torch.manual_seed(20)
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=4,
        modality_slices={"rgb": (0, 3), "depth": (3, 4)},
        base_channels=32,
        upsampler="dysample",
    )
    dysample_modules = [m for m in decoder.modules() if isinstance(m, DySample)]
    res_blocks = [m for m in decoder.modules() if isinstance(m, ResidualConvBlock)]
    assert dysample_modules, "ConvPatchDecoder must use DySample stages"
    assert res_blocks, "ConvPatchDecoder must use ResidualConvBlock stages"

    orig_interpolate = F.interpolate
    bilinear_calls: list[dict[str, object]] = []

    def spy_interpolate(*args, **kwargs):
        mode = kwargs.get("mode", args[3] if len(args) > 3 else "nearest")
        if mode == "bilinear":
            bilinear_calls.append({"args": args, "kwargs": kwargs})
        return orig_interpolate(*args, **kwargs)

    monkeypatch.setattr(F, "interpolate", spy_interpolate)

    tokens = torch.randn(2, 16, 32)
    out_pow2 = decoder(tokens, rows=4, cols=4, height=32, width=32)
    out_nonpow2 = decoder(tokens, rows=4, cols=4, height=29, width=31)
    assert out_pow2.shape == (2, 4, 32, 32)
    assert out_nonpow2.shape == (2, 4, 29, 31)
    assert bilinear_calls == [], f"Unexpected bilinear interpolate calls: {bilinear_calls}"


@pytest.mark.parametrize(
    ("batch", "rows", "cols", "height", "width", "modality_slices", "out_channels"),
    [
        (2, 4, 4, 32, 32, None, 3),
        (2, 2, 3, 16, 24, {"rgb": (0, 3), "depth": (3, 4)}, 4),
        (2, 2, 3, 19, 25, {"rgb": (0, 3), "depth": (3, 4), "flow": (4, 6)}, 6),
        (1, 4, 4, 4, 4, {"depth": (0, 1)}, 1),
    ],
)
def test_conv_patch_decoder_output_shapes_and_edge_cases(
    batch: int,
    rows: int,
    cols: int,
    height: int,
    width: int,
    modality_slices: dict[str, tuple[int, int]] | None,
    out_channels: int,
) -> None:
    """Req 3: forward maps (B, rows*cols, hidden_size) to (B, out_channels, height, width)."""
    torch.manual_seed(21)
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=out_channels,
        modality_slices=modality_slices,
        base_channels=32,
        upsampler="dysample",
    )
    tokens = torch.randn(batch, rows * cols, 32)
    out = decoder(tokens, rows=rows, cols=cols, height=height, width=width)
    assert out.shape == (batch, out_channels, height, width)
    assert torch.isfinite(out).all()


def test_conv_patch_decoder_zero_init_and_decoupled_modality_heads() -> None:
    """Req 3: Per-modality 3x3 output heads are zero-initialized and decoupled across slices."""
    torch.manual_seed(22)
    slices = {"rgb": (0, 3), "depth": (3, 4), "flow": (4, 6)}
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=6,
        modality_slices=slices,
        base_channels=32,
        upsampler="dysample",
    )
    heads = _head_convs_for_slices(decoder, slices)
    for name, head in heads.items():
        assert torch.equal(head.weight, torch.zeros_like(head.weight)), f"{name} weight not zero-init"
        if head.bias is not None:
            assert torch.equal(head.bias, torch.zeros_like(head.bias)), f"{name} bias not zero-init"

    tokens = torch.randn(2, 16, 32)
    out_init = decoder(tokens, rows=4, cols=4, height=32, width=32)
    assert torch.equal(out_init, torch.zeros_like(out_init))

    with torch.no_grad():
        heads["depth"].weight.fill_(0.05)
        if heads["depth"].bias is not None:
            heads["depth"].bias.fill_(0.1)

    out_perturbed = decoder(tokens, rows=4, cols=4, height=32, width=32)
    assert out_perturbed[:, 3:4].abs().sum().item() > 0.0
    assert torch.equal(out_perturbed[:, 0:3], torch.zeros_like(out_perturbed[:, 0:3]))
    assert torch.equal(out_perturbed[:, 4:6], torch.zeros_like(out_perturbed[:, 4:6]))


def test_conv_patch_decoder_gradient_flow() -> None:
    """Req 3: Gradients flow to heads at init and through tokens, DySample, and ResBlocks once active."""
    torch.manual_seed(23)
    slices = {"rgb": (0, 3), "depth": (3, 4)}
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=4,
        modality_slices=slices,
        base_channels=32,
        upsampler="dysample",
    )
    tokens = torch.randn(2, 16, 32, requires_grad=True)

    out_init = decoder(tokens, rows=4, cols=4, height=32, width=32)
    out_init.sum().backward()
    for name, head in _head_convs_for_slices(decoder, slices).items():
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all(), name
        if head.bias is not None:
            assert head.bias.grad is not None and head.bias.grad.abs().sum().item() > 0.0, name

    decoder.zero_grad(set_to_none=True)
    tokens.grad = None
    _perturb_heads(decoder, slices)

    out_active = decoder(tokens, rows=4, cols=4, height=32, width=32)
    F.mse_loss(out_active, torch.randn_like(out_active)).backward()

    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert tokens.grad.abs().sum().item() > 0.0
    for name, param in decoder.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"


def test_conv_patch_decoder_determinism() -> None:
    """Req 3: Repeated calls with identical weights and inputs are bitwise deterministic."""
    torch.manual_seed(24)
    slices = {"rgb": (0, 3), "depth": (3, 4)}
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=4,
        modality_slices=slices,
        base_channels=32,
        upsampler="dysample",
    )
    _perturb_heads(decoder, slices)
    tokens = torch.randn(2, 16, 32)
    assert torch.equal(
        decoder(tokens, rows=4, cols=4, height=32, width=32),
        decoder(tokens, rows=4, cols=4, height=32, width=32),
    )


def test_conv_patch_decoder_jvp_and_dysample_stats_preserved() -> None:
    """Req 1 & 3: torch.func.jvp works through ConvPatchDecoder without mutating DySample stats."""
    torch.manual_seed(25)
    slices = {"rgb": (0, 3), "depth": (3, 4)}
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=4,
        modality_slices=slices,
        base_channels=32,
        upsampler="dysample",
    )
    _perturb_heads(decoder, slices)
    with torch.no_grad():
        for m in decoder.modules():
            if isinstance(m, DySample):
                for p in m.parameters():
                    if p.abs().sum().item() == 0.0:
                        p.normal_(mean=0.0, std=0.05)

    base_tokens = torch.randn(2, 16, 32)
    _ = decoder(base_tokens, rows=4, cols=4, height=32, width=32)
    stats_before = _snapshot_dysample_stats(decoder)
    assert stats_before
    for norm, std, scope in stats_before:
        for stat in (norm, std, scope):
            assert stat.ndim == 0 and not stat.requires_grad and torch.isfinite(stat)

    jvp_tokens = torch.randn(2, 16, 32) * 2.5 - 0.7
    tangent = torch.randn_like(jvp_tokens)
    primal, jvp_out = torch.func.jvp(
        lambda tok: decoder(tok, rows=4, cols=4, height=32, width=32),
        (jvp_tokens,),
        (tangent,),
    )
    assert primal.shape == (2, 4, 32, 32)
    assert jvp_out.shape == (2, 4, 32, 32)
    assert torch.isfinite(primal).all()
    assert torch.isfinite(jvp_out).all()
    assert jvp_out.abs().sum().item() > 0.0

    for before_tuple, after_tuple in zip(stats_before, _snapshot_dysample_stats(decoder), strict=True):
        for before, after in zip(before_tuple, after_tuple, strict=True):
            assert torch.equal(before, after)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_conv_patch_decoder_supports_float32_and_bfloat16(dtype: torch.dtype) -> None:
    """Req 1 & 3: ConvPatchDecoder forward and backward support float32 and bfloat16."""
    torch.manual_seed(26)
    slices = {"rgb": (0, 3), "depth": (3, 4)}
    decoder = ConvPatchDecoder(
        hidden_size=32,
        out_channels=4,
        modality_slices=slices,
        base_channels=32,
        upsampler="dysample",
    ).to(dtype=dtype)
    _perturb_heads(decoder, slices)
    tokens = torch.randn(2, 16, 32, dtype=dtype, requires_grad=True)

    out = decoder(tokens, rows=4, cols=4, height=32, width=32)
    assert out.shape == (2, 4, 32, 32)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()


def test_rgb_frame_predictor_conv_decoder_loss_sampling_and_dysample_metrics() -> None:
    """Req 5: RGBFramePredictor with conv_decoder runs MeanFlow JVP, backprop, sampling, and logs dysample/* metrics."""
    torch.manual_seed(27)
    predictor = RGBFramePredictor(_make_conv_decoder_config(), num_predict_frames=2)

    batch_size, num_frames, height, width = 2, 2, 32, 32
    future_rgb = torch.randn(batch_size, num_frames, 3, height, width)
    future_geom = torch.randn(batch_size, num_frames, 1, height, width)
    geom_valid = torch.ones(batch_size, num_frames, 1, height, width, dtype=torch.float32)
    text_emb = torch.randn(batch_size, 4, 64)

    metrics = predictor.compute_loss(
        future_rgb=future_rgb,
        text_emb=text_emb,
        num_frames=num_frames,
        future_geometry=future_geom,
        geometry_valid=geom_valid,
    )
    assert isinstance(metrics, dict)
    for key in ("loss_rgb_total", "loss_rgb", "loss_depth"):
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

    with torch.no_grad():
        sampled = predictor.predict_future_frames(height, width, text_emb, num_frames=num_frames, num_steps=2)
        assert sampled.shape == (batch_size, num_frames, 4, height, width)
        assert torch.isfinite(sampled).all()

        multi = predictor.predict_n_future_frames(
            height,
            width,
            text_emb,
            n_hypotheses=2,
            num_frames=num_frames,
            num_steps=2,
        )
        assert multi["frames"].shape == (batch_size, 2, num_frames, 4, height, width)
        assert torch.isfinite(multi["frames"]).all()


def test_training_logger_logs_dysample_scalars_to_tb_and_loguru(tmp_path: Path) -> None:
    """Req 5: TrainingLogger.step() logs dysample/* scalars to TensorBoard and loguru when present."""
    torch.manual_seed(28)
    predictor = RGBFramePredictor(_make_conv_decoder_config(), num_predict_frames=2)
    metrics = predictor.compute_loss(
        future_rgb=torch.randn(2, 2, 3, 32, 32),
        text_emb=torch.randn(2, 4, 64),
        num_frames=2,
        future_geometry=torch.randn(2, 2, 1, 32, 32),
        geometry_valid=torch.ones(2, 2, 1, 32, 32),
    )

    tb_dir = tmp_path / "tb_dysample"
    args = SimpleNamespace(
        log_every=1,
        tb_image_every=0,
        tb_tpv_diagnostics=False,
        tensorboard_dir=str(tb_dir),
        tb_run_name="run_dysample",
    )
    messages: list[str] = []
    sink = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
    try:
        tlog = TrainingLogger(args, is_main=True)
        out_with_ds = SimpleNamespace(lang=1.0, act=0.5, vis=1.5, total=3.0, vis_sub=metrics)
        tlog.step(1, 1, 10, 1, out_with_ds, 1e-4, torch.zeros(1, 1, 3, 8, 8))
        tlog.close()
    finally:
        logger.remove(sink)

    joined = "\n".join(messages)
    assert "offset_norm" in joined
    assert "offset_std" in joined
    assert "scope_mean" in joined

    ea = EventAccumulator(str(tb_dir / "run_dysample"))
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    for key in ("dysample/offset_norm", "dysample/offset_std", "dysample/scope_mean"):
        assert key in scalar_tags, f"missing TensorBoard scalar {key} in {sorted(scalar_tags)}"

    tb_absent = tmp_path / "tb_no_dysample"
    args_absent = SimpleNamespace(
        log_every=1,
        tb_image_every=0,
        tb_tpv_diagnostics=False,
        tensorboard_dir=str(tb_absent),
        tb_run_name="run_absent",
    )
    tlog_absent = TrainingLogger(args_absent, is_main=True)
    out_without_ds = SimpleNamespace(
        lang=1.0,
        act=0.5,
        vis=1.5,
        total=3.0,
        vis_sub={"loss_rgb": 0.1, "loss_depth": 0.2},
    )
    tlog_absent.step(1, 1, 10, 1, out_without_ds, 1e-4, torch.zeros(1, 1, 3, 8, 8))
    tlog_absent.close()

    ea_absent = EventAccumulator(str(tb_absent / "run_absent"))
    ea_absent.Reload()
    absent_tags = set(ea_absent.Tags().get("scalars", []))
    assert not any(tag.startswith("dysample/") for tag in absent_tags)


def test_pretrain_mix_combined_best_dysample_config_loads() -> None:
    """Req 4: DySample pretrain config loads with conv_decoder and dysample upsampler."""
    from Halo_VLA.core.config.run_config import load_vla_config

    cfg = load_vla_config("configs/nimbus/pretrain_mix.yaml")
    assert cfg.model.world_model.dit.decoder_type == "conv_decoder"
    assert cfg.model.world_model.dit.upsampler == "dysample"


def test_dit_conv_decoder_x1_velocity_cancels_initial_noise() -> None:
    """Zero-init conv_decoder DiT converts x1_hat=0 to velocity=-x/(1-t), cancelling white noise."""
    from types import SimpleNamespace

    from Halo_VLA.nn.models.backbones.dit import DiT
    from Halo_VLA.nn.models.visual_prediction.mean_flow import MeanFlow

    cfg = SimpleNamespace(
        dit_in_channels=3,
        dit_out_channels=3,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_mlp_ratio=2.0,
        dit_max_resolution=64,
        emb_dim=32,
        dit_decoder_type="conv_decoder",
        dit_upsampler="dysample",
    )
    dit = DiT(cfg)
    cond = torch.zeros(1, 32)
    mf = MeanFlow()
    noise = torch.randn(1, 3, 32, 32)
    for steps in (1, 4):
        out = mf.sample(lambda z, r, t: dit(z, r, cond, interval=t - r), noise, steps=steps)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-4), f"steps={steps} max={out.abs().max()}"

