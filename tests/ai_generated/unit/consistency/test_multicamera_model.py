import pytest
import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.models.visual_prediction import VisualDiTPredictor
from Halo_VLA.models.visual_prediction.observed_frame import last_frame_per_camera


def test_last_frame_per_camera_picks_each_cameras_newest_frame():
    images = (
        torch.arange(6, dtype=torch.float32).view(1, 6, 1, 1, 1).expand(1, 6, 3, 2, 2)
    )  # 2 cameras x 3 frames
    last = last_frame_per_camera(images, 2)
    assert last.shape == (1, 2, 3, 2, 2) and last[0, :, 0, 0, 0].tolist() == [2.0, 5.0]


def test_several_cameras_need_geometry_only_targets_and_a_matching_frame_count():
    with pytest.raises(HaloVLAConfigError, match="without rgb"):
        HaloVLMConfig(
            num_cameras=2, world_model_targets=("rgb", "depth"), num_visual_predict_frames=10
        )
    with pytest.raises(HaloVLAConfigError, match="multiple"):
        HaloVLMConfig(num_cameras=3, world_model_targets=("depth",), num_visual_predict_frames=5)
    assert (
        HaloVLMConfig(
            num_cameras=3, world_model_targets=("depth",), num_visual_predict_frames=15
        ).num_cameras
        == 3
    )


def test_each_camera_frame_is_anchored_on_that_cameras_last_frame():
    cfg = HaloVLMConfig(
        world_model_targets=("depth",),
        dit_depth=1,
        dit_hidden_size=32,
        dit_num_heads=4,
        emb_dim=32,
        dit_patch_size=8,
        dit_max_resolution=32,
        num_cameras=2,
        num_visual_predict_frames=4,
    )
    cfg.img_mean, cfg.img_std = (0.5,) * 3, (0.5,) * 3
    model = VisualDiTPredictor(cfg, num_predict_frames=4).train()
    seen = []
    original = model._create_all_frame_contexts

    def spy(*args, context_frames=None, **kwargs):
        seen.append(context_frames)
        return original(*args, context_frames=context_frames, **kwargs)

    model._create_all_frame_contexts = spy
    anchors = torch.randn(1, 4, 3, 32, 32)  # one anchor per target frame
    geometry = torch.randn(1, 4, 1, 32, 32)
    model.compute_loss(
        torch.randn(1, 4, 3, 32, 32),
        torch.randn(1, 32),
        num_frames=4,
        last_context_frame=anchors,
        future_geometry=torch.cat([geometry, torch.zeros(1, 4, 3, 32, 32)], 2),
        geometry_valid=torch.ones(1, 4, 1, 32, 32),
        perceptual_weight=0.0,
    )
    assert torch.equal(seen[0], anchors)
