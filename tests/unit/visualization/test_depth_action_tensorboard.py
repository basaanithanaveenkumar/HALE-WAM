"""Unit tests for per-epoch Depth-Action Consistency TensorBoard diagnostics."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
from Navik_VLA.nn.models.consistency import DepthActionConsistency
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.visualization.depth_action_tensorboard import DepthActionTensorBoardLogger


class _FakeWriter:
    def __init__(self) -> None:
        self.images: dict[str, tuple[torch.Tensor, int]] = {}
        self.videos: dict[str, tuple[torch.Tensor, int]] = {}
        self.scalars: dict[str, tuple[float, int]] = {}

    def add_image(self, tag: str, img_tensor: torch.Tensor, global_step: int, dataformats: str = "CHW") -> None:
        assert dataformats == "CHW"
        self.images[tag] = (img_tensor, global_step)

    def add_video(self, tag: str, vid_tensor: torch.Tensor, global_step: int, fps: int = 4) -> None:
        self.videos[tag] = (vid_tensor, global_step)

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        self.scalars[tag] = (float(scalar_value), global_step)


def test_depth_action_tensorboard_logs_panels_and_scalars() -> None:
    torch.manual_seed(0)
    img_size = 64
    num_future = 4
    chunk_size = 8
    cfg = NavikVLMConfig(
        emb_dim=64,
        img_size=img_size,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        dit_patch_size=8,
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_time_freq_dim=64,
        dit_max_resolution=img_size,
        dit_num_sample_steps=2,
        world_model_targets=("depth", "normal"),
        num_visual_predict_frames=num_future,
        num_cameras=1,
        world_model_num_cameras=1,
        action_dim=14,
        state_dim=14,
        action_chunk_size=chunk_size,
        state_hidden_dims=(32, 64),
        flow_hidden_dim=64,
        flow_time_embed_dim=32,
        flow_num_ode_steps=2,
        gradient_checkpointing=False,
    )
    model = NavikVLM(cfg)
    tree, rigs, action_scale = SimulationBCDataset.consistency_metadata(img_size, cameras=("overhead_cam",))
    consistency = DepthActionConsistency(
        tree,
        rigs,
        frame_stride=2,
        chunk_size=chunk_size,
        action_mode="delta",
        action_scale=action_scale,
        weight=1.0,
        warmup_steps=0,
        ramp_steps=1,
    )

    batch = {
        "images": torch.randn(1, 2, 3, img_size, img_size),
        "input_ids": torch.tensor([[1, 2, cfg.state_token_id, cfg.world_video_token_id, cfg.action_token_id]]),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
        "states": torch.zeros(1, 1, 14),
        "actions": torch.zeros(1, chunk_size, 14),
        "future_frames": torch.randn(1, num_future, 3, img_size, img_size),
        "future_geometry": torch.zeros(1, num_future, 4, img_size, img_size),
        "future_valid": torch.ones(1, num_future, 1, img_size, img_size),
        "joint_states": torch.zeros(1, num_future + 1, 14),
        "joint_offsets": torch.zeros(1, num_future, 14),
        "depth_now": torch.full((1, 1, 1, img_size, img_size), 0.7),
    }

    writer = _FakeWriter()
    DepthActionTensorBoardLogger().log_epoch(writer, epoch=1, model=model, consistency=consistency, batch=batch)

    expected_imgs = {
        "depth_action/overhead_cam/rgb_depth_and_robot_overlay",
        "depth_action/overhead_cam/depth_error_with_robot",
        "depth_action/overhead_cam/robot_vs_depth_metrics",
    }
    assert expected_imgs.issubset(writer.images.keys())
    for tag in expected_imgs:
        img, step = writer.images[tag]
        assert step == 1
        assert img.ndim == 3 and img.shape[0] == 3
        assert torch.isfinite(img).all()

    assert "depth_action/overhead_cam/overlay_video" in writer.videos
    vid, vstep = writer.videos["depth_action/overhead_cam/overlay_video"]
    assert vstep == 1 and vid.ndim == 5 and vid.shape[2] == 3

    expected_scalars = {
        "depth_action_debug/overhead_cam/mean_abs_residual_cm",
        "depth_action_debug/overhead_cam/gt_sanity_residual_cm",
        "depth_action_debug/overhead_cam/pred_depth_mae_cm",
        "depth_action_debug/overhead_cam/visible_points",
        "depth_action_debug/consistency_weight",
        "depth_action_debug/consistency_steps",
    }
    assert expected_scalars.issubset(writer.scalars.keys())
    for tag in expected_scalars:
        val, step = writer.scalars[tag]
        assert step == 1
        assert torch.isfinite(torch.tensor(val))
