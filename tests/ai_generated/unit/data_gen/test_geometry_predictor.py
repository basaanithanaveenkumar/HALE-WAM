"""The world model for each choice of targets: channels, conditioning and losses."""

import pickle

import pytest
import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.exceptions import HaloVLAConfigError, ModelInputError
from Halo_VLA.models.visual_prediction import VisualDiTPredictor


def build(targets):
    cfg = HaloVLMConfig(
        world_model_targets=tuple(targets),
        dit_depth=1,
        dit_hidden_size=32,
        dit_num_heads=4,
        emb_dim=32,
        dit_patch_size=8,
        dit_max_resolution=32,
    )
    cfg.img_mean, cfg.img_std = (0.5,) * 3, (0.5,) * 3
    return VisualDiTPredictor(cfg, num_predict_frames=2).train()


def batch(size=32):
    return (
        torch.randn(2, 2, 3, size, size),
        torch.randn(2, 2, 4, size, size),
        torch.ones(2, 2, 1, size, size),
    )


def loss(model, with_labels=True):
    rgb, geo, valid = batch()
    extra = {"future_geometry": geo, "geometry_valid": valid} if with_labels else {}
    return model.compute_loss(
        rgb,
        torch.randn(2, 32),
        num_frames=2,
        last_context_frame=torch.randn(2, 3, 32, 32),
        perceptual_weight=0.0,
        **extra,
    )


def test_default_is_depth_and_normals():
    assert HaloVLMConfig().world_model_targets == ("depth", "normal")


@pytest.mark.parametrize(
    "targets, channels, geometry_terms",
    [
        (["depth", "normal"], 4, True),
        (["rgb", "depth", "normal"], 7, True),
        (["rgb"], 3, False),
        (["depth"], 1, True),
    ],
)
def test_each_choice_of_targets_trains_and_samples(targets, channels, geometry_terms):
    model = build(targets)
    out = loss(model)
    assert ("loss_geometry" in out) == geometry_terms
    out["loss_rgb_total"].backward()
    assert model.dit_rgb.unpatch_embed.weight.grad is not None
    assert model.eval().predict_future_frames(32, 32, torch.randn(1, 32), num_frames=2).shape == (
        1,
        2,
        channels,
        32,
        32,
    )


def test_geometry_without_labels_fails_clearly():
    with pytest.raises(ModelInputError, match="depth"):
        loss(build(["depth", "normal"]), with_labels=False)


def test_without_rgb_every_frame_is_conditioned_on_the_observed_frame():
    model = build(["depth", "normal"])
    seen = []
    original = model._create_all_frame_contexts

    def spy(*args, context_frames=None, **kwargs):
        seen.append(context_frames)
        return original(*args, context_frames=context_frames, **kwargs)

    model._create_all_frame_contexts = spy
    rgb, geo, valid = batch()
    last = torch.randn(2, 3, 32, 32)
    model.compute_loss(
        rgb,
        torch.randn(2, 32),
        num_frames=2,
        last_context_frame=last,
        perceptual_weight=0.0,
        future_geometry=geo,
        geometry_valid=valid,
    )
    assert torch.equal(seen[0][:, 0], last) and torch.equal(seen[0][:, 1], last)


def test_old_checkpoint_configs_keep_their_meaning():
    for geometry, expected in ((False, ("rgb",)), (True, ("rgb", "depth", "normal"))):
        config = HaloVLMConfig()
        state = dict(config.__dict__)
        del state["world_model_targets"]
        state["world_model_geometry"] = geometry
        old = HaloVLMConfig.__new__(HaloVLMConfig)
        old.__setstate__(state)
        assert old.world_model_targets == expected
        assert pickle.loads(pickle.dumps(old)).world_model_targets == expected


def test_bad_targets_are_rejected():
    with pytest.raises(HaloVLAConfigError):
        HaloVLMConfig(world_model_targets=())
    with pytest.raises(HaloVLAConfigError):
        HaloVLMConfig(world_model_targets=("depth", "infrared"))


def test_showcase_sampler_draws_a_geometry_only_model_as_a_picture():
    from Halo_VLA.visualization.showcase.frame_sampler import sample_frames_with_steps

    model = build(["depth", "normal"]).eval()
    states = sample_frames_with_steps(
        model, torch.randn(1, 32), torch.randn(1, 3, 32, 32), num_frames=2, num_steps=2
    )
    assert len(states) == 3 and all(state.shape == (1, 2, 3, 32, 32) for state in states)


def test_dit_warns_when_tokens_are_narrower_than_patches():
    # 8 * 8 * 7 = 448 values per patch do not fit a 32-wide token: samples would keep residual noise.
    from loguru import logger

    messages = []
    handler = logger.add(messages.append, level="WARNING")
    try:
        build(["rgb", "depth", "normal"])
    finally:
        logger.remove(handler)
    assert any("narrower than their patches" in str(m) for m in messages)
