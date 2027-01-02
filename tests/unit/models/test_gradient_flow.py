"""End-to-end gradient flow and single-sample overfit tests for NavikVLM, ACT Flow, and DiT world model."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.models.navik_vla.flow_action_head_mixin import FlowActionHeadMixin
from Navik_VLA.nn.blocks.heads.flow_action_decoder import FlowActionDecoder


def _assert_live_grad(tensor: torch.Tensor | None, label: str) -> float:
    assert tensor is not None, f"Missing gradient tensor for {label}"
    assert tensor.grad is not None, f"Gradient is None for {label}"
    assert torch.isfinite(tensor.grad).all(), f"Non-finite gradient for {label}"
    mag = float(tensor.grad.abs().max().item())
    assert mag > 0.0, f"Zero gradient for {label}"
    return mag


def _build_tiny_vlm() -> NavikVLM:
    cfg = NavikVLMConfig(
        img_size=32,
        patch_size=8,
        emb_dim=64,
        dec_num_layers=2,
        dec_num_heads=4,
        dec_mlp_dim=128,
        vocab_size=256,
        state_token_id=10,
        action_token_id=11,
        world_video_token_id=12,
        image_token_id=13,
        state_dim=14,
        action_dim=14,
        action_chunk_size=4,
        action_decoding="flow",
        flow_prediction="data",
        flow_hidden_dim=64,
        flow_num_layers=2,
        flow_num_heads=4,
        flow_sde_enabled=False,
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth"),
        dit_patch_size=4,
        dit_hidden_size=64,
        dit_depth=2,
        dit_num_heads=4,
        num_visual_predict_frames=2,
        dit_spatial_highway_channels=3,
        dit_cfg_dropout_prob=0.0,
        meanflow_warmup_steps=100,
        ego_motion_enabled=True,
    )
    return NavikVLM(cfg)


def test_gradient_flow_reaches_all_input_layers() -> None:
    """Action and world-model losses both backprop cleanly to raw images, states, and every stem."""
    torch.manual_seed(0)
    model = _build_tiny_vlm().train()
    cfg = model.config

    images = torch.randn(1, 2, 3, 32, 32, requires_grad=True)
    states = torch.randn(1, 2, 14, requires_grad=True)
    input_ids = torch.tensor(
        [[cfg.image_token_id, cfg.image_token_id, cfg.state_token_id, cfg.state_token_id, cfg.world_video_token_id, cfg.world_video_token_id, cfg.action_token_id]],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)

    _, act_h, vis_ctx, queries = model(
        images=images,
        input_ids=input_ids,
        attention_mask=attention_mask,
        states=states,
    )
    assert act_h is not None and vis_ctx is not None

    # 1. Verify action-chunk branch independently from output head back to raw inputs.
    target_actions = torch.randn(1, 4, 14)
    action_mask = torch.ones(1, 4)
    act_loss = model.compute_flow_loss(act_h, target_actions, action_mask)
    assert torch.isfinite(act_loss)
    model.zero_grad(set_to_none=True)
    images.grad = None
    states.grad = None
    act_loss.backward(retain_graph=True)

    _assert_live_grad(images, "images (action)")
    _assert_live_grad(states, "states (action)")
    _assert_live_grad(model.flow_matching_action_decoder.action_out_proj.weight, "flow.action_out_proj")
    _assert_live_grad(model.flow_matching_action_decoder.action_in_proj.weight, "flow.action_in_proj")
    _assert_live_grad(model.flow_matching_action_decoder.obs_proj[0].weight, "flow.obs_proj")
    _assert_live_grad(model.causal_decoder.layers[0].norm1.weight, "causal_decoder.layers[0]")
    _assert_live_grad(model.state_encoder.mlp[0].weight, "state_encoder")
    _assert_live_grad(model.vit_vision_encoder.patch_emb.proj.weight, "vit_vision_encoder.patch_emb")

    # 2. Verify world-model branch independently from DiT heads back to raw inputs.
    # DiT uses two-level AdaLN-Zero init: step 1 opens zero-init final_layer,
    # step 2 opens zero-init block adaLN_modulation gates so blocks[0] gets live grad on step 3.
    warmup_opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    vp = model.meanflow_visual_predictor
    assert vp is not None
    future_frames = torch.randn(1, 2, 3, 32, 32)
    future_geometry = torch.randn(1, 2, 4, 32, 32)
    geometry_valid = torch.ones(1, 2, 1, 32, 32)
    for _ in range(2):
        _, act_h_w, vis_ctx_w, queries_w = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            states=states,
        )
        wm_out = vp.compute_loss(
            future_frames,
            vis_ctx_w,
            present_frame=images[:, -1],
            future_geometry=future_geometry,
            geometry_valid=geometry_valid,
            world_video_query_hiddens=queries_w,
            action_hiddens=act_h_w,
        )
        wm_loss = wm_out["loss_rgb_total"] + wm_out.get("loss_geometry", 0.0)
        assert torch.isfinite(wm_loss)
        warmup_opt.zero_grad(set_to_none=True)
        wm_loss.backward()
        warmup_opt.step()

    # Re-run forward + backward after 2 warmup steps and confirm gradients reach raw inputs and every stem.
    _, act_h2, vis_ctx2, queries2 = model(
        images=images,
        input_ids=input_ids,
        attention_mask=attention_mask,
        states=states,
    )
    wm_out2 = vp.compute_loss(
        future_frames,
        vis_ctx2,
        present_frame=images[:, -1],
        future_geometry=future_geometry,
        geometry_valid=geometry_valid,
        world_video_query_hiddens=queries2,
        action_hiddens=act_h2,
    )
    wm_loss2 = wm_out2["loss_rgb_total"] + wm_out2.get("loss_geometry", 0.0)
    model.zero_grad(set_to_none=True)
    images.grad = None
    states.grad = None
    wm_loss2.backward()

    _assert_live_grad(images, "images (world_model)")
    _assert_live_grad(states, "states (world_model)")
    _assert_live_grad(next(vp.dit_rgb.blocks[0].parameters()), "dit_rgb.blocks[0]")
    _assert_live_grad(vp.dit_rgb.patch_embed.weight, "dit_rgb.patch_embed")
    _assert_live_grad(model.causal_decoder.layers[0].norm1.weight, "causal_decoder.layers[0] (wm)")
    _assert_live_grad(model.state_encoder.mlp[0].weight, "state_encoder (wm)")
    _assert_live_grad(model.vit_vision_encoder.patch_emb.proj.weight, "vit_vision_encoder.patch_emb (wm)")


def test_action_chunk_transformer_overfits_single_sample() -> None:
    """ACT FlowActionDecoder with data prediction and active-slot masking overfits one sample cleanly."""

    class _Head(FlowActionHeadMixin):
        def __init__(self) -> None:
            self.action_chunk_size = 4
            self.action_dim = 70
            self.flow_num_ode_steps = 8
            self.config = type(
                "C",
                (),
                {"flow_sde_enabled": False, "delta_actions_enabled": False, "action_smoothness_weight": 0.0},
            )()
            self.flow_matching_action_decoder = FlowActionDecoder(
                action_dim_flat=4 * 70,
                obs_dim=32,
                hidden_dim=64,
                prediction="data",
                chunk_size=4,
                action_dim=70,
                num_layers=2,
                num_heads=4,
            )

    torch.manual_seed(0)
    head = _Head()
    dim_mask = torch.zeros(1, 70)
    dim_mask[0, 56:70] = 1.0
    target = torch.zeros(1, 4, 70)
    t_curve = torch.linspace(0.0, 1.0, 4).unsqueeze(1)
    target[0, :, 56:70] = 0.3 * torch.sin(t_curve + torch.linspace(-1.0, 1.0, 14).unsqueeze(0))
    act_mask = torch.ones(1, 4)
    cond = torch.randn(1, 1, 32)
    opt = torch.optim.Adam(head.flow_matching_action_decoder.parameters(), lr=3e-3)
    loss_val = 1.0
    for _ in range(55):
        loss = head.compute_flow_loss(cond, target, act_mask, action_dim_mask=dim_mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.item())
    assert loss_val < 0.005
    sampled = head.sample_actions(cond, num_steps=8, action_dim_mask=dim_mask)
    assert float(sampled[:, :, :, :56].abs().max()) == 0.0
    active_mae = float((sampled[:, 0, :, 56:70] - target[:, :, 56:70]).abs().mean().item())
    assert active_mae < 0.05


def test_world_model_dit_overfits_single_rgb_depth_sample() -> None:
    """MeanFlow RGB+Depth DiT overfits a single structured future frame pair."""
    torch.manual_seed(0)
    vp = _build_tiny_vlm().meanflow_visual_predictor
    assert vp is not None
    vp.train()

    ctx = torch.randn(1, 64)
    present = torch.linspace(-0.5, 0.5, 32).view(1, 1, 1, 32).expand(1, 3, 32, 32).clone()
    future_rgb = torch.linspace(0.5, -0.5, 32).view(1, 1, 1, 32).expand(1, 2, 3, 32, 32).clone()
    future_geom = torch.zeros(1, 2, 4, 32, 32)
    future_geom[:, :, 0] = 0.4
    future_valid = torch.ones(1, 2, 1)

    geometry_valid = torch.ones(1, 2, 1, 32, 32)
    opt = torch.optim.AdamW(vp.parameters(), lr=3e-3)
    first_loss: float | None = None
    last_loss = 0.0
    for _ in range(60):
        out = vp.compute_loss(
            future_rgb,
            ctx,
            present_frame=present,
            future_geometry=future_geom,
            geometry_valid=geometry_valid,
        )
        loss = out["loss_rgb_total"] + out.get("loss_geometry", 0.0)
        if first_loss is None:
            first_loss = float(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
    assert first_loss is not None and last_loss < 0.5 * first_loss
