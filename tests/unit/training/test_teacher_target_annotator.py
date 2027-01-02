"""Unit tests for unified WebDataset teacher-target annotation, codec round-trip, and CLI guards."""

from __future__ import annotations

import argparse
import importlib.util
import math
from typing import Any

import numpy as np
import pytest
import torch
from hale_core.data.webdataset import SampleCodec
from torch.utils.data import DataLoader

import Navik_VLA.training.teacher_target_annotator as annotator_mod
from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.data.datasets.eo_dataset.eo_io import eo_collate_fn
from Navik_VLA.data.generation.geometry_encoding import LOG_DEPTH_SCALE, encode_depth
from Navik_VLA.training.teacher_target_annotator import TeacherTargetAnnotator
from Navik_VLA.training.webdataset_cli import WebDatasetCliOptions


class _FakeDinoEncoder:
    """Deterministic zero-VRAM fake DINOv2 encoder for CPU unit tests."""

    EMBED_DIM = 16

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2",
        pretrained: bool = True,
        img_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.img_size = img_size
        self.to_devices: list[str] = []
        self.eval_called = False
        self.calls: list[tuple[tuple[int, ...], int, int, float, float]] = []

    def to(self, device: str | torch.device) -> _FakeDinoEncoder:
        self.to_devices.append(str(device))  # record device transitions including CPU offload
        return self

    def eval(self) -> _FakeDinoEncoder:
        self.eval_called = True
        return self

    def __call__(self, pixels: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        # Record input shape, requested patch grid, and [0, 1] pixel bounds.
        self.calls.append(
            (
                tuple(pixels.shape),
                rows,
                cols,
                float(pixels.min().item()),
                float(pixels.max().item()),
            )
        )
        num_frames = pixels.size(0)
        num_patches = rows * cols
        base = torch.arange(num_frames * num_patches * self.EMBED_DIM, dtype=torch.float32)
        scaled = (base % 17) / 16.0  # bounded deterministic fp16-safe values
        return scaled.view(num_frames, num_patches, self.EMBED_DIM)  # (F, P, D)


class _FakeDA3Estimator:
    """Deterministic zero-VRAM fake DA3 depth estimator returning increasing metric depth."""

    DEFAULT_DA3_MODEL = "depth-anything/DA3-SMALL"

    def __init__(
        self,
        model_id: str = DEFAULT_DA3_MODEL,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.calls: list[tuple[tuple[int, ...], np.dtype]] = []
        self.released = False

    def predict(self, frames_rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(frames_rgb)
        self.calls.append((arr.shape, arr.dtype))
        num_frames, height, width, _ = arr.shape
        # Present frame at 1.0 m; each future frame moves strictly further away (+0.5 m step).
        depths = np.empty((num_frames, height, width), dtype=np.float32)
        for idx in range(num_frames):
            depths[idx] = 1.0 + 0.5 * idx
        return depths

    def release(self) -> None:
        self.released = True


class _ForbidDA3Estimator:
    """Fake depth estimator that fails immediately if instantiated or invoked."""

    DEFAULT_DA3_MODEL = "depth-anything/DA3-SMALL"
    instantiated = 0
    predict_calls = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        type(self).instantiated += 1
        raise AssertionError("DA3DepthEstimator must not be instantiated when future_geometry exists")

    def predict(self, frames_rgb: np.ndarray) -> np.ndarray:
        type(self).predict_calls += 1
        raise AssertionError("DA3DepthEstimator.predict must not be called when future_geometry exists")

    def release(self) -> None:
        return None


def _make_sample(
    *,
    num_images: int = 2,
    num_future: int = 3,
    img_size: int = 32,
    action_steps: int = 4,
    action_dim: int = 6,
    state_dim: int = 6,
    seq_len: int = 8,
    seed: int = 0,
    include_legacy_keys: bool = False,
    include_existing_geometry: bool = False,
) -> dict[str, Any]:
    """Build a small deterministic dataset sample matching ``eo_collate_fn`` expectations."""
    gen = torch.Generator().manual_seed(seed)
    images = torch.randn(num_images, 3, img_size, img_size, generator=gen)  # (N, 3, H, W)
    future_frames = torch.randn(num_future, 3, img_size, img_size, generator=gen)  # (F, 3, H, W)
    input_ids = torch.arange(1, seq_len + 1, dtype=torch.long)  # (L,)
    attention_mask = torch.ones(seq_len, dtype=torch.long)  # (L,)
    labels = input_ids.clone()  # (L,)
    actions = torch.randn(action_steps, action_dim, generator=gen)  # (T_act, A)
    action_mask = torch.ones(action_steps, dtype=torch.long)  # (T_act,)
    states = torch.randn(1, state_dim, generator=gen)  # (1, S)
    state_mask = torch.ones(1, dtype=torch.long)  # (1,)

    sample: dict[str, Any] = {
        "images": images,
        "future_frames": future_frames,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "actions": actions,
        "action_mask": action_mask,
        "states": states,
        "state_mask": state_mask,
        "num_images": num_images,
        "pad_token_id": 0,
    }
    if include_legacy_keys:
        sample["dino_key"] = f"legacy-dino-{seed}"
        sample["depth_key"] = f"legacy-depth-{seed}"
    if include_existing_geometry:
        # Distinctive sentinel tensors mimicking SimulationBCDataset ground-truth geometry.
        sample["future_geometry"] = torch.full((num_future, 4, img_size, img_size), 0.37, dtype=torch.float32)
        sample["future_depth_residual"] = torch.full((num_future, 1, img_size, img_size), 0.12, dtype=torch.float32)
        sample["future_valid"] = torch.ones((num_future, 1, img_size, img_size), dtype=torch.float32)
        sample["depth_now"] = torch.full((1, 1, img_size, img_size), 1.25, dtype=torch.float32)
    return sample


def test_annotator_adds_dino_and_depth_targets_and_releases_teachers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req (a): annotator writes fp16 DINO & DA3 targets with positive depth residuals and releases teachers."""
    created_dino: list[_FakeDinoEncoder] = []
    created_da3: list[_FakeDA3Estimator] = []

    def _build_dino(*args: Any, **kwargs: Any) -> _FakeDinoEncoder:
        enc = _FakeDinoEncoder(*args, **kwargs)
        created_dino.append(enc)
        return enc

    def _build_da3(*args: Any, **kwargs: Any) -> _FakeDA3Estimator:
        est = _FakeDA3Estimator(*args, **kwargs)
        created_da3.append(est)
        return est

    monkeypatch.setattr(annotator_mod, "DinoTargetEncoder", _build_dino)
    monkeypatch.setattr(annotator_mod, "DA3DepthEstimator", _build_da3)

    img_size = 32
    dit_patch_size = 8
    num_future = 3
    expected_patches = (img_size // dit_patch_size) ** 2  # 4 * 4 = 16
    raw_samples = [_make_sample(num_future=num_future, img_size=img_size, seed=idx) for idx in range(2)]

    annotator = TeacherTargetAnnotator(
        raw_samples,
        targets=("rgb", "depth", "normal", "depth_residual", "dino"),
        img_size=img_size,
        dit_patch_size=dit_patch_size,
        device="cpu",
    )
    # Teachers are lazy-loaded; nothing instantiated before iteration begins.
    assert len(created_dino) == 0
    assert len(created_da3) == 0

    annotated = list(annotator)
    assert len(annotated) == 2

    # Teachers must be instantiated once and released after iteration completes.
    assert len(created_dino) == 1
    assert len(created_da3) == 1
    assert annotator._dino_encoder is None
    assert annotator._depth_estimator is None
    assert "cpu" in created_dino[0].to_devices
    assert created_dino[0].eval_called is True
    assert created_da3[0].released is True

    # Fake teachers received bounded [0, 1] RGB pixels and uint8 HWC frames.
    assert len(created_dino[0].calls) == 2
    for shape, rows, cols, min_v, max_v in created_dino[0].calls:
        assert shape == (num_future, 3, img_size, img_size)
        assert (rows, cols) == (4, 4)
        assert 0.0 <= min_v <= max_v <= 1.0
    assert len(created_da3[0].calls) == 2
    for arr_shape, arr_dtype in created_da3[0].calls:
        assert arr_shape == (1 + num_future, img_size, img_size, 3)
        assert arr_dtype == np.uint8

    # Check shapes, fp16 dtypes, hand-worked log-depth residuals, and non-mutation of inputs.
    expected_d_fut = np.array([1.5, 2.0, 2.5], dtype=np.float32)
    expected_enc_fut = encode_depth(expected_d_fut)
    expected_residuals = (np.log(expected_d_fut) - math.log(1.0)) / LOG_DEPTH_SCALE

    for raw, out in zip(raw_samples, annotated):
        assert "future_dino_targets" not in raw
        assert "future_geometry" not in raw

        dino_t = out["future_dino_targets"]
        depth_now = out["depth_now"]
        future_geom = out["future_geometry"]
        depth_res = out["future_depth_residual"]
        future_valid = out["future_valid"]

        assert dino_t.dtype == torch.float16
        assert dino_t.shape == (num_future, expected_patches, _FakeDinoEncoder.EMBED_DIM)

        assert depth_now.dtype == torch.float16
        assert depth_now.shape == (1, 1, img_size, img_size)
        # fp16 tolerance: exact 1.0 is representable in float16.
        torch.testing.assert_close(depth_now.float(), torch.ones(1, 1, img_size, img_size), atol=1e-3, rtol=1e-3)

        assert future_geom.dtype == torch.float16
        assert future_geom.shape == (num_future, 4, img_size, img_size)

        assert depth_res.dtype == torch.float16
        assert depth_res.shape == (num_future, 1, img_size, img_size)

        assert future_valid.dtype == torch.float16
        assert future_valid.shape == (num_future, 1, img_size, img_size)
        assert bool((future_valid == 1.0).all())

        # Strictly positive and increasing log-depth residuals for increasing depth (1.0 -> 1.5 -> 2.0 -> 2.5 m).
        assert bool((depth_res > 0.0).all())
        for f_idx in range(num_future):
            expected_res_t = torch.full((1, img_size, img_size), float(expected_residuals[f_idx]))
            expected_enc_t = torch.full((img_size, img_size), float(expected_enc_fut[f_idx]))
            # fp16 precision has ~1e-3 relative accuracy around [0.5, 2.0]; atol=1e-2 covers rounding safely.
            torch.testing.assert_close(depth_res[f_idx].float(), expected_res_t, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(future_geom[f_idx, 0].float(), expected_enc_t, atol=1e-2, rtol=1e-2)
        assert float(depth_res[2].mean()) > float(depth_res[1].mean()) > float(depth_res[0].mean())


def test_annotator_preserves_existing_future_geometry_and_skips_da3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req (b): pre-existing future_geometry (e.g. simulation_bc) is untouched and DA3 is never called."""
    _ForbidDA3Estimator.instantiated = 0
    _ForbidDA3Estimator.predict_calls = 0
    monkeypatch.setattr(annotator_mod, "DinoTargetEncoder", _FakeDinoEncoder)
    monkeypatch.setattr(annotator_mod, "DA3DepthEstimator", _ForbidDA3Estimator)

    img_size = 32
    dit_patch_size = 8
    num_future = 2
    sim_sample = _make_sample(
        num_future=num_future,
        img_size=img_size,
        seed=7,
        include_existing_geometry=True,
    )
    orig_geom = sim_sample["future_geometry"].clone()
    orig_res = sim_sample["future_depth_residual"].clone()
    orig_valid = sim_sample["future_valid"].clone()
    orig_depth_now = sim_sample["depth_now"].clone()

    annotator = TeacherTargetAnnotator(
        [sim_sample],
        targets=("rgb", "depth", "normal", "depth_residual", "dino"),
        img_size=img_size,
        dit_patch_size=dit_patch_size,
        device="cpu",
    )
    annotated = list(annotator)
    assert len(annotated) == 1
    out = annotated[0]

    # DA3 estimator was neither instantiated nor invoked.
    assert _ForbidDA3Estimator.instantiated == 0
    assert _ForbidDA3Estimator.predict_calls == 0

    # Existing simulator geometry tensors are preserved completely untouched (values & float32 dtype).
    assert out["future_geometry"].dtype == torch.float32
    torch.testing.assert_close(out["future_geometry"], orig_geom, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out["future_depth_residual"], orig_res, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out["future_valid"], orig_valid, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out["depth_now"], orig_depth_now, atol=0.0, rtol=0.0)

    # DINOv2 targets are still attached in fp16.
    assert "future_dino_targets" in out
    assert out["future_dino_targets"].dtype == torch.float16
    assert out["future_dino_targets"].shape == (num_future, 16, _FakeDinoEncoder.EMBED_DIM)


def test_annotator_strips_legacy_dino_key_and_depth_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req (c): legacy dino_key and depth_key entries are stripped without mutating source samples."""
    monkeypatch.setattr(annotator_mod, "DinoTargetEncoder", _FakeDinoEncoder)
    monkeypatch.setattr(annotator_mod, "DA3DepthEstimator", _FakeDA3Estimator)

    sample = _make_sample(img_size=32, num_future=2, seed=3, include_legacy_keys=True)
    annotator = TeacherTargetAnnotator(
        [sample],
        targets=("rgb", "depth", "dino"),
        img_size=32,
        dit_patch_size=8,
        device="cpu",
    )
    out = list(annotator)[0]

    assert "dino_key" not in out
    assert "depth_key" not in out
    # Source dict remains unmutated.
    assert sample["dino_key"] == "legacy-dino-3"
    assert sample["depth_key"] == "legacy-depth-3"

    # Legacy keys are also stripped even when no teachers are enabled.
    passthrough = TeacherTargetAnnotator([sample], targets=(), img_size=32, dit_patch_size=8)
    out_empty = list(passthrough)[0]
    assert "dino_key" not in out_empty
    assert "depth_key" not in out_empty


def test_sample_codec_round_trip_and_eo_collate_fn_stacking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Req (d): SampleCodec round-trip preserves tensors; eo_collate_fn casts geometry to fp32 and keeps DINO fp16."""
    monkeypatch.setattr(annotator_mod, "DinoTargetEncoder", _FakeDinoEncoder)
    monkeypatch.setattr(annotator_mod, "DA3DepthEstimator", _FakeDA3Estimator)

    img_size = 32
    dit_patch_size = 8
    num_future = 2
    raw_samples = [
        _make_sample(num_images=2, num_future=num_future, img_size=img_size, seed=10, include_legacy_keys=True),
        _make_sample(num_images=3, num_future=num_future, img_size=img_size, seed=20, include_legacy_keys=True),
    ]
    annotator = TeacherTargetAnnotator(
        raw_samples,
        targets=("rgb", "depth", "normal", "depth_residual", "dino"),
        img_size=img_size,
        dit_patch_size=dit_patch_size,
        device="cpu",
    )
    annotated = list(annotator)

    codec = SampleCodec()
    decoded_samples: list[dict[str, Any]] = []
    for idx, sample in enumerate(annotated):
        encoded = codec.encode(sample, key=f"{idx:09d}")  # serialize sample to WebDataset entries
        decoded = codec.decode(encoded)  # deserialize back into Python dict
        assert set(decoded.keys()) == set(sample.keys())
        assert "dino_key" not in decoded
        assert "depth_key" not in decoded
        for key, orig_val in sample.items():
            dec_val = decoded[key]
            if torch.is_tensor(orig_val):
                assert torch.is_tensor(dec_val)
                assert dec_val.shape == orig_val.shape
                assert dec_val.dtype == orig_val.dtype
                torch.testing.assert_close(dec_val, orig_val, atol=0.0, rtol=0.0)
            else:
                assert dec_val == orig_val
        decoded_samples.append(decoded)

    batch = eo_collate_fn(decoded_samples)
    batch_size = len(decoded_samples)
    num_patches = (img_size // dit_patch_size) ** 2

    # Geometry keys are stacked and promoted to float32 for stable losses.
    assert batch["depth_now"].shape == (batch_size, 1, 1, img_size, img_size)
    assert batch["depth_now"].dtype == torch.float32
    assert batch["future_geometry"].shape == (batch_size, num_future, 4, img_size, img_size)
    assert batch["future_geometry"].dtype == torch.float32
    assert batch["future_depth_residual"].shape == (batch_size, num_future, 1, img_size, img_size)
    assert batch["future_depth_residual"].dtype == torch.float32
    assert batch["future_valid"].shape == (batch_size, num_future, 1, img_size, img_size)
    assert batch["future_valid"].dtype == torch.float32

    # DINOv2 patch targets remain float16 after collation.
    assert batch["future_dino_targets"].shape == (batch_size, num_future, num_patches, _FakeDinoEncoder.EMBED_DIM)
    assert batch["future_dino_targets"].dtype == torch.float16

    # Stacked values match individual decoded samples.
    expected_geom = torch.stack([s["future_geometry"] for s in decoded_samples], dim=0).float()
    expected_dino = torch.stack([s["future_dino_targets"] for s in decoded_samples], dim=0)
    torch.testing.assert_close(batch["future_geometry"], expected_geom, atol=0.0, rtol=0.0)
    torch.testing.assert_close(batch["future_dino_targets"], expected_dino, atol=0.0, rtol=0.0)


def test_webdataset_fingerprint_changes_with_teacher_settings_and_split() -> None:
    """Req (e): fingerprint changes on world_model_targets, dino_model_name, dit_patch_size, and split."""
    args = argparse.Namespace(
        dataset="egocentric",
        max_samples=100,
        num_predict_frames=5,
        model_overrides={},
        model_option=[],
    )
    base_cfg = NavikVLMConfig(
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth", "dino"),
        dino_model_name="vit_small_patch14_dinov2",
        dit_patch_size=8,
    )

    fp_base = WebDatasetCliOptions.fingerprint(args, config=base_cfg, split="train")
    fp_repeat = WebDatasetCliOptions.fingerprint(args, config=base_cfg, split="train")
    assert fp_base == fp_repeat  # deterministic hash

    # 1. Changing world_model_targets changes the fingerprint.
    cfg_targets = NavikVLMConfig(
        enable_visual_dit=True,
        world_model_targets=("rgb", "dino"),
        dino_model_name="vit_small_patch14_dinov2",
        dit_patch_size=8,
    )
    cfg_rgb_only = NavikVLMConfig(
        enable_visual_dit=True,
        world_model_targets=("rgb",),
        dino_model_name="vit_small_patch14_dinov2",
        dit_patch_size=8,
    )
    fp_targets = WebDatasetCliOptions.fingerprint(args, config=cfg_targets, split="train")
    fp_rgb_only = WebDatasetCliOptions.fingerprint(args, config=cfg_rgb_only, split="train")
    assert fp_targets != fp_base
    assert fp_rgb_only != fp_base
    assert fp_rgb_only != fp_targets

    # 2. Changing dino_model_name changes the fingerprint.
    cfg_dino_model = NavikVLMConfig(
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth", "dino"),
        dino_model_name="vit_base_patch14_dinov2",
        dit_patch_size=8,
    )
    fp_dino_model = WebDatasetCliOptions.fingerprint(args, config=cfg_dino_model, split="train")
    assert fp_dino_model != fp_base

    # 3. Changing dit_patch_size changes the fingerprint.
    cfg_patch = NavikVLMConfig(
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth", "dino"),
        dino_model_name="vit_small_patch14_dinov2",
        dit_patch_size=16,
    )
    fp_patch = WebDatasetCliOptions.fingerprint(args, config=cfg_patch, split="train")
    assert fp_patch != fp_base

    # 4. Changing split ("val" vs "train") changes the fingerprint.
    fp_val = WebDatasetCliOptions.fingerprint(args, config=base_cfg, split="val")
    assert fp_val != fp_base


def test_prepare_loader_requires_webdataset_when_teacher_targets_enabled() -> None:
    """Req (f): prepare_loader raises NavikVLAConfigError when teachers are enabled and webdataset is False."""
    dummy_loader = DataLoader([_make_sample(img_size=32, num_future=2)], batch_size=1)
    args = argparse.Namespace(webdataset=False, dataset="egocentric")
    teacher_cfg = NavikVLMConfig(
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth", "dino"),
    )

    with pytest.raises(NavikVLAConfigError, match="webdataset"):
        WebDatasetCliOptions.prepare_loader(dummy_loader, args, config=teacher_cfg)

    # RGB-only (no teacher targets) still passes through unchanged when webdataset is False.
    rgb_only_cfg = NavikVLMConfig(enable_visual_dit=True, world_model_targets=("rgb",))
    returned = WebDatasetCliOptions.prepare_loader(dummy_loader, args, config=rgb_only_cfg)
    assert returned is dummy_loader

    # Visual DiT disabled also passes through unchanged.
    no_dit_cfg = NavikVLMConfig(enable_visual_dit=False, world_model_targets=("rgb", "depth", "dino"))
    returned_no_dit = WebDatasetCliOptions.prepare_loader(dummy_loader, args, config=no_dit_cfg)
    assert returned_no_dit is dummy_loader


def test_legacy_separate_teacher_cache_modules_are_removed() -> None:
    """Req (g): legacy DinoTargetCache and DA3DepthCache modules no longer exist."""
    assert importlib.util.find_spec("Navik_VLA.nn.models.visual_prediction.dino_target_cache") is None
    assert importlib.util.find_spec("Navik_VLA.data.generation.geometry.da3_depth_cache") is None
