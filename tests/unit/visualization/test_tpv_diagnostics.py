"""Unit tests for encoder attention maps and TPV-only TensorBoard diagnostics."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from Halo_VLA.visualization.tpv_tensorboard import TpvTensorBoardLogger, build_tpv_epoch_panel


class _DummyVision(nn.Module):
    def __init__(self, in_chans: int = 3, dim: int = 16, grid: int = 8) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=4, stride=4)
        self.grid = grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.proj(x)  # [B, C, H_f, W_f]
        return feat.flatten(2).transpose(1, 2)  # [B, N, C]


class _DummyTpvLifter(nn.Module):
    def __init__(self, channels: int = 16, triplane_mode: bool = True) -> None:
        super().__init__()
        self.triplane_mode = triplane_mode
        self.xy_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.xz_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.yz_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(
        self,
        spatial: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        cam_to_ego: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        feat = spatial[:, 0]  # [B, C, H_f, W_f]
        if not self.triplane_mode:
            return SimpleNamespace(planes={})
        xy = self.xy_conv(torch.nn.functional.adaptive_avg_pool2d(feat, (6, 6)))
        xz = self.xz_conv(torch.nn.functional.adaptive_avg_pool2d(feat, (6, 4)))
        yz = self.yz_conv(torch.nn.functional.adaptive_avg_pool2d(feat, (6, 4)))
        return SimpleNamespace(planes={"xy": xy, "xz": xz, "yz": yz})


class _DummyModel(nn.Module):
    def __init__(self, triplane_mode: bool = True) -> None:
        super().__init__()
        self.vit_vision_encoder = _DummyVision()
        self.spatial_lifter = _DummyTpvLifter(triplane_mode=triplane_mode)


class _SpyWriter:
    def __init__(self) -> None:
        self.images: dict[str, torch.Tensor] = {}
        self.scalars: dict[str, float] = {}

    def add_image(self, tag: str, img: torch.Tensor, step: int, dataformats: str = "CHW") -> None:
        self.images[tag] = img

    def add_scalar(self, tag: str, val: float, step: int) -> None:
        self.scalars[tag] = float(val)


def test_tpv_logger_emits_all_diagnostics_for_tpv_lifter() -> None:
    model = _DummyModel(triplane_mode=True)
    batch = {"images": torch.randn(2, 3, 32, 32)}
    writer = _SpyWriter()

    TpvTensorBoardLogger().log_epoch(writer, epoch=1, model=model, batch=batch)

    expected_images = {
        "epoch/encoder_attention",
        "epoch/tpv_planes",
        "epoch/tpv_joint_pca",
        "epoch/tpv_indep_pca",
        "epoch/tpv_cross_plane_cos",
        "epoch/tpv_kmeans",
        "epoch/tpv_3d_intersect",
        "epoch/tpv_volumetric_sweep",
        "epoch/tpv_svd_spectrum",
        "epoch/tpv_batch_sim_matrix",
        "epoch/tpv_gradient_saliency",
    }
    assert expected_images.issubset(writer.images.keys())
    for tag, tensor in writer.images.items():
        assert tensor.dim() == 3 and tensor.size(0) == 3, f"bad shape for {tag}: {tensor.shape}"
        assert torch.isfinite(tensor).all(), f"non-finite pixels in {tag}"
        assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0

    for plane in ("xy", "xz", "yz"):
        assert f"tpv/effective_rank_{plane}" in writer.scalars
        assert f"tpv/mean_norm_{plane}" in writer.scalars
        assert f"tpv/var_share_{plane}" in writer.scalars
        assert f"tpv/spatial_std_{plane}" in writer.scalars
        assert f"tpv/batch_std_{plane}" in writer.scalars
        assert f"tpv/blank_input_cos_{plane}" in writer.scalars
    assert "tpv/height_var_ratio_xz" in writer.scalars
    assert "tpv/height_var_ratio_yz" in writer.scalars


def test_tpv_logger_skips_tpv_diagnostics_for_non_tpv_lifter() -> None:
    model = _DummyModel(triplane_mode=False)
    batch = {"images": torch.randn(2, 3, 32, 32)}
    writer = _SpyWriter()

    TpvTensorBoardLogger().log_epoch(writer, epoch=1, model=model, batch=batch)

    assert "epoch/encoder_attention" in writer.images
    assert not any(k.startswith("epoch/tpv") for k in writer.images)
    assert not writer.scalars
    assert build_tpv_epoch_panel(model, batch) is None


def test_build_tpv_epoch_panel_backward_compatible() -> None:
    model = _DummyModel(triplane_mode=True)
    batch = {"images": torch.randn(1, 3, 32, 32)}
    panel = build_tpv_epoch_panel(model, batch)
    assert panel is not None and panel.shape == (3, 32, 128)


def test_real_tpvformer_lifter_non_square_resolution_and_config_gate() -> None:
    import tempfile
    from Halo_VLA.core.config.run_config import load_vla_config
    from Halo_VLA.nn.blocks.lifting.spatial_lifter import SpatialLifter
    from Halo_VLA.training.training_logger import TrainingLogger

    cfg = load_vla_config("configs/nimbus/midtrain.yaml")
    assert cfg.logging.tb_tpv_diagnostics is False

    class _RealTpvModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vit_vision_encoder = _DummyVision(dim=16)
            self.spatial_lifter = SpatialLifter(
                lifting_type="tpvformer",
                in_channels=16,
                out_channels=16,
                lift_channels=16,
                resolution=(12, 10, 4),
                x_bounds=(0.1, 1.3),
                y_bounds=(-0.6, 0.6),
                z_bounds=(-0.3, 0.7),
                num_layers=1,
                num_heads=4,
                output_triplanes=True,
            )

    model = _RealTpvModel()
    batch = {"images": torch.randn(2, 3, 32, 32)}
    with tempfile.TemporaryDirectory() as tmpdir:
        args_off = SimpleNamespace(log_every=1, tensorboard_dir=tmpdir, tb_run_name="off", tb_image_every=0, tb_tpv_diagnostics=False)
        tl_off = TrainingLogger(args_off, is_main=True)
        spy_off = _SpyWriter()
        tl_off.writer = spy_off  # type: ignore[assignment]
        tl_off.epoch_tpv(1, model, batch)
        assert not spy_off.images and not spy_off.scalars

        args_on = SimpleNamespace(log_every=1, tensorboard_dir=tmpdir, tb_run_name="on", tb_image_every=0, tb_tpv_diagnostics=True)
        tl_on = TrainingLogger(args_on, is_main=True)
        spy_on = _SpyWriter()
        tl_on.writer = spy_on  # type: ignore[assignment]
        tl_on.epoch_tpv(1, model, batch)
        assert "epoch/encoder_attention" in spy_on.images
        assert "epoch/tpv_volumetric_sweep" in spy_on.images
        assert "epoch/tpv_3d_intersect" in spy_on.images
        assert "tpv/height_var_ratio_xz" in spy_on.scalars
