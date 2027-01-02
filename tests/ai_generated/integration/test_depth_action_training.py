"""One training step of a tiny model with the depth-action consistency term (CPU, no data files)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "unit" / "consistency"))
from tiny_robot import build  # noqa: E402

from Navik_VLA.core.config import NavikVLMConfig  # noqa: E402
from Navik_VLA.nn.models.consistency import DepthActionConsistency  # noqa: E402
from Navik_VLA.nn.models.navik_vla import NavikVLM  # noqa: E402
from Navik_VLA.nn.blocks.kinematics import CameraRig  # noqa: E402
from Navik_VLA.training.training_step import NavikVLATrainingStep  # noqa: E402

SIZE, FRAMES, CHUNK = 32, 2, 6


def build_model(cameras: int):
    config = NavikVLMConfig(
        emb_dim=64,
        vit_num_layers=1,
        vit_num_heads=2,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=2,
        dec_mlp_dim=64,
        use_moe=False,
        img_size=SIZE,
        patch_size=16,
        action_dim=2,
        state_dim=2,
        action_chunk_size=CHUNK,
        gradient_checkpointing=False,
        world_model_targets=("depth",),
        num_visual_predict_frames=FRAMES * cameras,
        num_cameras=cameras,
        dit_depth=1,
        dit_hidden_size=32,
        dit_num_heads=4,
        dit_patch_size=8,
        dit_max_resolution=SIZE,
    )
    config.img_mean, config.img_std = (0.5,) * 3, (0.5,) * 3
    return NavikVLM(config)


def build_batch(model, cameras: int):
    c = model.config
    images = 1 + 0  # frames per camera in the history
    ids = (
        [c.image_token_id] * (images * cameras)
        + [c.state_token_id, 7]
        + [c.world_video_token_id] * (FRAMES * cameras)
        + [c.action_token_id, 8]
    )
    input_ids = torch.tensor([ids])
    labels = input_ids.clone()
    labels[:, : images * cameras + 2] = -100
    return {
        "images": torch.randn(1, images * cameras, 3, SIZE, SIZE),
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "actions": torch.randn(1, CHUNK, 2),
        "action_mask": torch.ones(1, CHUNK, dtype=torch.long),
        "states": torch.zeros(1, 1, 2),
        "image_mask": torch.ones(1, images * cameras, dtype=torch.long),
        "future_frames": torch.randn(1, FRAMES * cameras, 3, SIZE, SIZE),
        "future_geometry": torch.cat(
            [
                torch.randn(1, FRAMES * cameras, 1, SIZE, SIZE),
                torch.zeros(1, FRAMES * cameras, 3, SIZE, SIZE),
            ],
            2,
        ),
        "future_valid": torch.ones(1, FRAMES * cameras, 1, SIZE, SIZE),
        "joint_states": torch.tensor([[[0.2, -0.3]] * (FRAMES + 1)]),
        "joint_offsets": torch.zeros(1, FRAMES, 2),
        "depth_now": torch.full((1, cameras, 1, SIZE, SIZE), 1.0),
    }


def build_term(cameras: int, detach: bool):
    model, _, tree, _ = build()
    rigs = [
        CameraRig.from_mujoco(model, "wrist", "wrist", SIZE),
        CameraRig.from_mujoco(model, "fixed", "fixed", SIZE),
    ][:cameras]
    return DepthActionConsistency(
        tree,
        rigs,
        frame_stride=2,
        chunk_size=CHUNK,
        warmup_steps=0,
        ramp_steps=1,
        detach_depth=detach,
        dynamic_threshold=100.0,
        tolerance=0.0,
    )


def grad_sum(module) -> float:
    return sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)


def step_only_consistency(cameras: int, detach: bool):
    torch.manual_seed(0)
    model = build_model(cameras)
    step = NavikVLATrainingStep(
        model,
        action_loss_weight=0.0,
        visual_loss_weight=0.0,
        consistency=build_term(cameras, detach),
    )
    out = step(build_batch(model, cameras))
    out.total.backward()
    return model, out


@pytest.mark.parametrize("cameras", [1, 2])
def test_the_term_trains_the_action_head_and_leaves_the_depth_head_alone_by_default(cameras):
    model, out = step_only_consistency(cameras, detach=True)
    assert torch.isfinite(out.total) and float(out.vis_sub["loss_depth_action"]) > 0
    assert (
        "depth_estimate" not in out.vis_sub
    )  # tensors for the term are not left in the logged scalars
    assert grad_sum(model.flow_matching_action_decoder) > 0  # the action head learned from it
    assert grad_sum(model.meanflow_visual_predictor.dit_rgb) == 0.0  # the depth head did not


def test_with_detach_off_the_depth_head_learns_from_it_too():
    model, _ = step_only_consistency(1, detach=False)
    assert grad_sum(model.meanflow_visual_predictor.dit_rgb) > 0


def test_a_step_without_the_term_is_unchanged():
    torch.manual_seed(0)
    model = build_model(1)
    out = NavikVLATrainingStep(model)(build_batch(model, 1))
    assert "loss_depth_action" not in out.vis_sub and torch.isfinite(out.total)
