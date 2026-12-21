"""Unit tests for Master PPO tuning, 100%+100% pretrain_mix config, and 70-D ALOHA [56:70] RL slot alignment."""

from __future__ import annotations

import torch
from hale_core.config.load import load_registered_config

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.rl.config.trunk_config import TrunkConfig
from Halo_VLA.rl.policy.flow_actor import FlowActor
from Halo_VLA.rl.policy.hale_trunk import HaleTrunk


def test_master_ppo_and_midtrain_configs_validate() -> None:
    mid = load_vla_config("configs/nimbus/midtrain.yaml")
    assert mid.model.action.action_dim == 70
    assert mid.model.action.state_dim == 70
    assert list(mid.model.world_model.targets) == [
        "rgb",
        "depth",
        "dino",
    ]

    mix = load_vla_config("configs/nimbus/pretrain_mix.yaml")
    assert mix.data.max_samples is None

    ppo_cfg = load_registered_config("configs/nimbus/ppo.yaml", schema="vlm_ppo")
    assert ppo_cfg.judge.name == "sim_height"
    assert ppo_cfg.judge.baseline_score == 0.0
    assert ppo_cfg.ppo.lr == 8.0e-06
    assert ppo_cfg.ppo.critic_lr == 0.002
    assert ppo_cfg.ppo.critic_warmup == 5
    assert ppo_cfg.ppo.clip == 0.15
    assert ppo_cfg.ppo.target_kl == 0.012
    assert ppo_cfg.ppo.episodes_per_iteration == 12
    assert ppo_cfg.ppo.batch_size == 120
    assert ppo_cfg.initial_std == 0.05


def test_flow_actor_reads_aloha_56_70_slot_when_action_dim_is_70() -> None:
    cfg = HaloVLMConfig(
        emb_dim=32,
        img_size=32,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        enable_visual_dit=False,
        action_dim=70,
        state_dim=70,
        action_chunk_size=4,
        state_hidden_dims=(16, 32),
        flow_hidden_dim=32,
        flow_num_layers=1,
        flow_num_heads=4,
        flow_time_embed_dim=16,
        gradient_checkpointing=False,
    )
    from Halo_VLA.nn.models.halo_vla import HaloVLM

    vlm = HaloVLM(cfg)
    trunk = HaleTrunk(TrunkConfig(), state_dim=14, prompt=(torch.tensor([2, vlm.config.state_token_id, vlm.config.action_token_id]), torch.ones(3, dtype=torch.long)), vlm=vlm)
    actor = FlowActor(trunk, act_dim=14, initial_std=0.05)

    # Zero out decoder output projection, set bias[56:70] = 0.75 and bias[:14] = -0.5.
    with torch.no_grad():
        actor.flow_decoder.action_out_proj.weight.zero_()
        actor.flow_decoder.action_out_proj.bias.zero_()
        actor.flow_decoder.action_out_proj.bias[:14] = -0.5
        actor.flow_decoder.action_out_proj.bias[56:70] = 0.75

    obs = torch.zeros(2, trunk.feature_dim)
    mean = actor(obs)
    assert mean.shape == (2, 14)
    assert torch.allclose(mean, torch.full((2, 14), 0.75), atol=1e-4)

    # Also verify HaleTrunk packs 14-D ALOHA state into [56:70] while returning [emb_dim + 14].
    out = trunk(torch.zeros(1, 32, 32, 3, dtype=torch.uint8), torch.ones(1, 14))
    assert out.shape == (1, cfg.emb_dim + 14)


def test_hale_trunk_maps_27d_env_state_into_14d_aloha_layout() -> None:
    from Halo_VLA.nn.models.halo_vla import HaloVLM

    cfg = HaloVLMConfig(
        emb_dim=32,
        img_size=32,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        enable_visual_dit=False,
        action_dim=70,
        state_dim=70,
        action_chunk_size=4,
        state_hidden_dims=(16, 32),
        flow_hidden_dim=32,
        flow_num_layers=1,
        flow_num_heads=4,
        flow_time_embed_dim=16,
        gradient_checkpointing=False,
    )
    vlm = HaloVLM(cfg)
    captured: list[torch.Tensor] = []
    orig_encode = vlm.state_encoder.forward

    def _spy(states: torch.Tensor):
        captured.append(states.detach().clone())
        return orig_encode(states)

    vlm.state_encoder.forward = _spy  # type: ignore[method-assign]
    trunk = HaleTrunk(
        TrunkConfig(),
        state_dim=27,
        prompt=(
            torch.tensor([2, vlm.config.state_token_id, vlm.config.action_token_id]),
            torch.ones(3, dtype=torch.long),
        ),
        vlm=vlm,
    )
    st_27 = torch.arange(1, 28, dtype=torch.float32).unsqueeze(0)
    out = trunk(torch.zeros(1, 32, 32, 3, dtype=torch.uint8), st_27)
    assert out.shape == (1, cfg.emb_dim + 27)
    packed = captured[0][0]
    expected_14 = torch.tensor(
        [1, 2, 3, 4, 5, 6, 19, 7, 8, 9, 10, 11, 12, 26], dtype=torch.float32
    )
    assert torch.allclose(packed[56:70], expected_14)
    assert torch.allclose(packed[:56], torch.zeros(56))
