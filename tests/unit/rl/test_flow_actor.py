"""Unit tests for FlowActor reusing HaloVLM's flow_matching_action_decoder in RL."""

from __future__ import annotations

import torch

from Halo_VLA.nn.models.halo_vla.pretrained_lora_adapter import PretrainedLoRAAdapter
from Halo_VLA.rl.config.trunk_config import TrunkConfig
from Halo_VLA.rl.policy.flow_actor import FlowActor
from Halo_VLA.rl.policy.hale_trunk import HaleTrunk


def test_flow_actor_reuses_flow_decoder_and_trains_lora_only() -> None:
    cfg = TrunkConfig(img_size=32, patch_size=8, emb_dim=32, num_layers=1, num_heads=2)
    prompt = (torch.randint(0, 100, (1, 16)), torch.ones(1, 16, dtype=torch.long))
    trunk = HaleTrunk(cfg, state_dim=14, prompt=prompt)
    PretrainedLoRAAdapter.apply(trunk.vlm, r=4, alpha=8, dropout=0.0)
    trunk.eval().requires_grad_(False)

    actor = FlowActor(trunk, act_dim=14, initial_std=0.08, num_steps=2)
    actor.restore_trainable_adapters(pretrained_lora=True)

    assert actor.flow_decoder is trunk.vlm.flow_matching_action_decoder
    obs = torch.randn(2, trunk.feature_dim)
    dist = actor.distribution(obs)
    act = dist.sample()
    assert act.shape == (2, 14)

    loss = -dist.log_prob(act).sum()
    loss.backward()

    has_lora_grad = False
    for name, param in actor.named_parameters():
        if "lora_" in name or name == "log_std":
            assert param.requires_grad is True
            if param.grad is not None:
                has_lora_grad = True
        else:
            assert param.requires_grad is False
    assert has_lora_grad is True


def test_hale_trunk_expands_calibration_for_multi_camera_history() -> None:
    cfg = TrunkConfig(img_size=32, patch_size=8, emb_dim=32, num_layers=1, num_heads=2)
    prompt = (torch.randint(0, 100, (1, 16)), torch.ones(1, 16, dtype=torch.long))
    trunk = HaleTrunk(cfg, state_dim=14, prompt=prompt)
    trunk.model_config.num_cameras = 3
    trunk.camera_intrinsics = torch.eye(3).unsqueeze(0).expand(3, -1, -1).clone()
    trunk.camera_extrinsics = torch.eye(4).unsqueeze(0).expand(3, -1, -1).clone()
    trunk.has_calibration.fill_(True)

    captured: dict[str, torch.Tensor] = {}
    orig_vlm = trunk.vlm

    class _SpyVLM(torch.nn.Module):
        def forward(self, *, images, input_ids, attention_mask, states, calibration=None):
            captured["intrinsics"] = calibration["intrinsics"]
            captured["cam_to_ego"] = calibration["cam_to_ego"]
            return None, torch.zeros(images.size(0), 1, trunk.model_config.emb_dim), None, None

    trunk.vlm = _SpyVLM()
    try:
        out = trunk(torch.randint(0, 255, (2, 9, 32, 32, 3), dtype=torch.uint8), torch.zeros(2, 14))
    finally:
        trunk.vlm = orig_vlm

    assert out.shape == (2, trunk.feature_dim)
    assert captured["intrinsics"].shape == (2, 9, 3, 3)
    assert captured["cam_to_ego"].shape == (2, 9, 4, 4)


def test_flow_actor_full_trainable_mode() -> None:
    cfg = TrunkConfig(img_size=32, patch_size=8, emb_dim=32, num_layers=1, num_heads=2)
    prompt = (torch.randint(0, 100, (1, 16)), torch.ones(1, 16, dtype=torch.long))
    trunk = HaleTrunk(cfg, state_dim=14, prompt=prompt)
    PretrainedLoRAAdapter.apply(trunk.vlm, r=4, alpha=8, dropout=0.0)
    trunk.eval().requires_grad_(False)

    actor = FlowActor(trunk, act_dim=14, initial_std=0.08, num_steps=2)
    actor.restore_trainable_adapters(pretrained_lora=False)

    assert all(p.requires_grad for p in actor.parameters())
    assert not any(
        p.requires_grad for n, p in trunk.vlm.named_parameters() if not n.startswith("flow_matching_action_decoder.")
    )


def test_hale_trunk_world_model_and_world_tokens_flags() -> None:
    import Halo_VLA.rl.config  # noqa: F401
    from hale_core.config.load import load_registered_config

    ppo_cfg = load_registered_config("configs/nimbus/ppo.yaml", schema="vlm_ppo")
    assert ppo_cfg.trunk.use_world_model is False
    assert ppo_cfg.trunk.use_world_tokens is True
    assert HaleTrunk._resolve_num_predict_frames(ppo_cfg.trunk) == 6

    no_tok_cfg = ppo_cfg.trunk.model_copy(update={"use_world_tokens": False})
    assert HaleTrunk._resolve_num_predict_frames(no_tok_cfg) == 0
    assert HaleTrunk._build_model_config(ppo_cfg.trunk, state_dim=14).enable_visual_dit is False
    wm_on_cfg = ppo_cfg.trunk.model_copy(update={"use_world_model": True})
    assert HaleTrunk._build_model_config(wm_on_cfg, state_dim=14).enable_visual_dit is True
