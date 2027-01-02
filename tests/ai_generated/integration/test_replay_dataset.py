"""A replayed dataset through DROIDDataset: several cameras and the consistency fields (needs the replay output)."""

import os
from pathlib import Path

import pytest
import torch

ROOT = (
    Path(os.environ.get("HALE_SIM_ROOT", Path(__file__).parents[3]))
    / "outputs"
    / "data"
    / "aloha_bimanual_replay"
)
pytestmark = pytest.mark.skipif(
    not (ROOT / "kinematics").exists(), reason="needs hale-wam-sim-replay output"
)
CAMERAS = (
    "observation.images.wrist_image_left",
    "observation.images.wrist_image_right",
    "observation.images.exterior_image_1_left",
)


def dataset(cameras):
    from Navik_VLA.data.generation import GeometryCache
    from Navik_VLA.data.datasets.droid_dataset import DROIDDataset
    from Navik_VLA.data.datasets.droid_dataset.droid_config import DROIDConfig

    config = DROIDConfig(
        data_root=str(ROOT),
        camera=cameras[0],
        cameras=cameras if len(cameras) > 1 else None,
        action_dim=14,
        state_dim=14,
        num_sample_frames=3,
        num_predict_frames=5,
        frame_stride=5,
        max_samples=1,
        consistency=True,
        max_seq_len=400,
    )
    return DROIDDataset(config, geometry_cache=GeometryCache(ROOT / "geometry", 224, teacher="sim"))


def test_one_camera_item_has_the_consistency_fields():
    item = dataset(CAMERAS[:1])[10]
    assert item["future_geometry"].shape == (5, 4, 224, 224) and item["depth_now"].shape == (
        1,
        1,
        224,
        224,
    )
    assert item["joint_states"].shape == (6, 14) and item["joint_offsets"].shape == (5, 14)
    assert item["images"].shape[0] == 3 and torch.isfinite(item["depth_now"]).all()


def test_several_cameras_are_stacked_camera_major_with_one_query_per_frame():
    data = dataset(CAMERAS)
    item = data[10]
    assert (
        item["images"].shape[0] == 9
        and item["future_geometry"].shape[0] == 15
        and item["depth_now"].shape[0] == 3
    )
    wv = int((item["input_ids"] == 49155).sum())  # <halo_world_video>
    assert wv == 15
