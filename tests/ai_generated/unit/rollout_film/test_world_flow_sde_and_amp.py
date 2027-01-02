"""Unit tests for configurable world targets (ego-motion, optical flow, N depths),
SDE Flow Matching RL log-probabilities, MPS mixed precision resolution, and epoch pretrain visuals."""

from __future__ import annotations

import numpy as np
import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.consistency.multi_hypothesis_consistency import MultiHypothesisDepthConsistency
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.blocks.kinematics import CameraRig, KinematicTree
from Navik_VLA.nn.blocks.kinematics.kinematic_tree import HINGE
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Navik_VLA.nn.blocks.heads import EgoMotionHead, FlowActionDecoder
from Navik_VLA.rl.policy import SDEFlowPolicy
from Navik_VLA.training.lean_trainer import resolve_amp_dtype
from Navik_VLA.visualization.showcase.image_conversion import to_rgb


def _mini_config(**overrides) -> NavikVLMConfig:
    defaults = dict(
        emb_dim=32,
        vit_num_layers=1,
        vit_num_heads=2,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=2,
        dec_mlp_dim=64,
        img_size=32,
        patch_size=16,
        state_dim=4,
        action_dim=6,
        action_chunk_size=4,
        flow_hidden_dim=64,
        flow_time_embed_dim=16,
        flow_num_ode_steps=6,
        dit_depth=1,
        dit_hidden_size=32,
        dit_num_heads=2,
        dit_max_resolution=32,
        dit_patch_size=8,
        dit_num_sample_steps=2,
        num_visual_predict_frames=2,
        gradient_checkpointing=False,
    )
    defaults.update(overrides)
    return NavikVLMConfig(**defaults)


def test_world_model_depth_optical_flow_and_ego_motion_omit_rgb_normals():
    targets = WorldModelTargets(["depth", "optical_flow"])
    assert not targets.has_rgb
    assert not targets.has_normal
    assert targets.has_depth
    assert targets.has_optical_flow
    assert targets.channels == 3  # depth(1) + optical_flow(2)

    cfg = _mini_config(world_model_targets=("depth", "optical_flow"), ego_motion_enabled=True)
    model = NavikVLM(cfg)
    assert model.meanflow_visual_predictor.ego_motion_head is not None
    assert model.meanflow_visual_predictor.optical_flow_loss is not None
    assert model.meanflow_visual_predictor.geometry_loss.has_normal is False

    img = torch.randn(1, 2, 3, 32, 32)
    ids = torch.tensor(
        [[1, cfg.image_token_id, cfg.state_token_id, cfg.action_token_id, cfg.world_video_token_id, cfg.world_video_token_id]]
    )
    mask = torch.ones_like(ids)
    st = torch.randn(1, 2, 4)
    _, _, ctx, q = model(img, ids, mask, st)

    loss, sub = model.compute_visual_prediction_loss(
        img,
        None,
        ctx,
        q,
        future_frames=torch.randn(1, 2, 3, 32, 32),
        future_geometry=torch.zeros(1, 2, 4, 32, 32),
        future_valid=torch.ones(1, 2, 1, 32, 32),
        future_optical_flow=torch.randn(1, 2, 2, 32, 32),
        future_ego_motion=torch.randn(1, 2, 6),
    )
    assert torch.isfinite(loss)
    assert "loss_ego_motion" in sub
    assert "ego_motion_pred" in sub and sub["ego_motion_pred"].shape == (1, 2, 6)

    n_out = model.predict_n_depth_futures(img, ctx, num_frames=2, n_hypotheses=3, world_video_query_hiddens=q)
    assert n_out["depth"].shape == (1, 3, 2, 1, 32, 32)
    assert n_out["optical_flow"].shape == (1, 3, 2, 2, 32, 32)
    assert n_out["ego_motion"].shape == (1, 3, 2, 6)
    assert "rgb" not in n_out
    assert "normal" not in n_out


def test_ego_motion_to_se3_returns_valid_rigid_transforms():
    pose = torch.tensor([[0.1, -0.2, 0.05, 0.2, -0.1, 0.3]])
    se3 = EgoMotionHead.to_se3(pose)
    assert se3.shape == (1, 4, 4)
    rot = se3[0, :3, :3]
    torch.testing.assert_close(rot.T @ rot, torch.eye(3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(se3[0, :3, 3], pose[0, :3])


def test_sde_flow_sampler_trajectories_probs_and_ppo_gradient():
    torch.manual_seed(0)
    dec = FlowActionDecoder(action_dim_flat=24, obs_dim=32, hidden_dim=64, time_embed_dim=16)
    policy = SDEFlowPolicy(dec, action_chunk_size=4, action_dim=6, num_steps=6, sigma=0.2, schedule="cosine")
    cond = torch.randn(2, 32)
    roll = policy.sample_trajectories(cond, n_trajectories=4)

    assert roll["actions"].shape == (2, 4, 4, 6)
    assert roll["log_probs"].shape == (2, 4)
    assert torch.isfinite(roll["log_probs"]).all()
    torch.testing.assert_close(roll["probs"].sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)
    assert (roll["actions"][:, 0] - roll["actions"][:, 1]).abs().max() > 1e-3

    # Re-evaluation of exact same chain yields ratio == 1.0 before gradient step.
    new_lp, _ = policy.evaluate_chain(cond, roll["chain"])
    torch.testing.assert_close(new_lp, roll["log_probs"], atol=1e-4, rtol=1e-4)

    loss, info = policy.ppo_loss(cond, roll["chain"], roll["log_probs"], torch.ones_like(roll["log_probs"]))
    assert abs(info["approx_kl"]) < 1e-4
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())


def test_navik_vlm_sde_action_sampling_and_multi_hypothesis_consistency():
    cfg = _mini_config(
        world_model_targets=("depth",),
        flow_sde_enabled=True,
        flow_sde_sigma=0.15,
        flow_num_trajectories=3,
        world_model_num_depth_hypotheses=3,
    )
    model = NavikVLM(cfg)
    img = torch.randn(1, 2, 3, 32, 32)
    ids = torch.tensor([[1, cfg.image_token_id, cfg.state_token_id, cfg.action_token_id]])
    mask = torch.ones_like(ids)
    st = torch.randn(1, 2, 4)
    _, ah, _, _ = model(img, ids, mask, st)

    sde = model.sample_actions_sde(ah, num_trajectories=3)
    assert sde["trajectories"].shape == (1, 3, 1, 4, 6)
    assert sde["log_probs"].shape == (1, 3, 1)
    re_lp, _ = model.evaluate_action_sde_log_prob(ah, sde["chain"])
    torch.testing.assert_close(re_lp, sde["log_probs"], atol=1e-4, rtol=1e-4)

    # Synthetic tree + moving rig to verify N-trajectory x N-depth consistency scoring without RGB/normals.
    eye4 = np.eye(4, dtype=np.float32)
    tree = KinematicTree(
        body_names=["world", "wrist"],
        body_parent=np.array([-1, 0], dtype=np.int32),
        body_local=np.stack([eye4, eye4], axis=0),
        body_reference=np.stack([eye4, eye4], axis=0),
        joint_body=np.array([1, 1], dtype=np.int32),
        joint_type=np.array([HINGE, HINGE], dtype=np.int32),
        joint_axis=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        joint_anchor=np.zeros((2, 3), dtype=np.float32),
        joint_zero=np.zeros(2, dtype=np.float32),
        joint_input=np.array([0, 1], dtype=np.int32),
        joint_rest=np.zeros(2, dtype=np.float32),
        input_names=["j0", "j1"],
        point_body=np.zeros(0, dtype=np.int32),
        point_local=np.zeros((0, 3), dtype=np.float32),
    )
    rig = CameraRig(
        key="wrist_cam",
        name="wrist_cam",
        intrinsics=[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]],
        size=32,
        mount="moving",
        body="wrist",
    )
    scorer = MultiHypothesisDepthConsistency(tree, rig, frame_stride=2)
    scored = scorer.score_trajectories(
        depth_now=torch.ones(1, 1, 32, 32),
        depth_hypotheses=torch.ones(1, 3, 2, 1, 32, 32),
        action_trajectories=torch.randn(1, 3, 4, 2),
        states_now=torch.zeros(1, 2),
        ego_motion=torch.zeros(1, 3, 2, 6),
    )
    assert scored["residuals"].shape == (1, 3)
    torch.testing.assert_close(scored["consistency_probs"].sum(dim=-1), torch.ones(1), atol=1e-5, rtol=1e-5)

    # Default config outputs 1 depth hypothesis and uses it across all N trajectories for consistency.
    cfg_default_depth = _mini_config(
        world_model_targets=("depth",),
        ego_motion_enabled=True,
        flow_sde_enabled=True,
        flow_num_trajectories=3,
    )
    assert cfg_default_depth.world_model_num_depth_hypotheses == 1
    model_d1 = NavikVLM(cfg_default_depth)
    _, ah1, ctx1, q1 = model_d1(img, ids, mask, st)
    depth_only_default = model_d1.predict_n_depth_futures(img, ctx1, num_frames=2, world_video_query_hiddens=q1)
    assert depth_only_default["depth"].shape == (1, 1, 2, 1, 32, 32)
    consistent = model_d1.predict_actions_with_depth_consistency(
        past_rgb=img,
        action_hiddens=ah1,
        depth_now=torch.ones(1, 1, 32, 32),
        states_now=torch.zeros(1, 2),
        consistency_scorer=scorer,
        visual_context_emb=ctx1,
        world_video_query_hiddens=q1,
        num_future_frames=2,
    )
    assert consistent["depth_hypotheses"].shape == (1, 1, 2, 1, 32, 32)
    assert consistent["trajectories"].shape == (1, 3, 1, 4, 6)
    assert consistent["residuals"].shape == (1, 3)
    assert consistent["best_actions"].shape == (1, 1, 4, 6)


def test_resolve_amp_dtype_and_to_rgb_multichannel():
    assert resolve_amp_dtype("auto", torch.device("mps")) == (torch.bfloat16, False)
    assert resolve_amp_dtype("bf16", torch.device("mps")) == (torch.bfloat16, False)
    assert resolve_amp_dtype("fp16", torch.device("mps")) == (torch.float16, False)
    assert resolve_amp_dtype("fp16", torch.device("cuda")) == (torch.float16, True)
    assert resolve_amp_dtype("fp32", torch.device("mps")) == (None, False)

    assert to_rgb(torch.randn(1, 16, 16)).shape == (16, 16, 3)
    assert to_rgb(torch.randn(2, 16, 16)).shape == (16, 16, 3)
    assert to_rgb(torch.randn(4, 16, 16)).shape == (16, 16, 3)
