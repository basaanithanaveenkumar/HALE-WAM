"""Tests for simulation BC dataset, per-epoch 3-GIF visualizer, and inference latency wrapper."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.dataloader.simulation_bc_dataset import build_simulation_bc_dataloader
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.profiling.inference_vla_wrapper import InferenceHaloVLMWrapper
from Halo_VLA.utils import log_module_parameters
from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer

ROOT = Path(__file__).resolve().parents[3]
ALOHA_XML = ROOT / "mujoco_menagerie" / "aloha" / "scene.xml"
ALT_XML = ROOT / "ext_pkgs" / "mujoco_menagerie" / "aloha" / "scene.xml"


def _tiny_vla() -> tuple[HaloVLM, HaloVLMConfig]:
    cfg = HaloVLMConfig(
        emb_dim=64,
        img_size=64,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        enable_visual_dit=False,
        action_dim=14,
        state_dim=14,
        action_chunk_size=16,
        action_hidden_dims=(64, 32),
        state_hidden_dims=(32, 64),
        flow_hidden_dim=128,
        flow_time_embed_dim=32,
        depth_action_consistency_enabled=False,
        gradient_checkpointing=False,
    )
    return HaloVLM(cfg).eval(), cfg


def test_inference_wrapper_and_parameter_summary():
    model, cfg = _tiny_vla()
    stats = log_module_parameters(model, model_name="TinyVLA")
    assert "non_trainable" in stats["TOTAL"]
    assert stats["TOTAL"]["total"] == stats["TOTAL"]["trainable"] + stats["TOTAL"]["non_trainable"]

    wrapper = InferenceHaloVLMWrapper(model, include_world_model=False)
    ids = torch.tensor([[cfg.image_token_id, cfg.state_token_id, cfg.action_token_id]])
    actions, _ = wrapper(torch.randn(1, 1, 3, 64, 64), ids, torch.ones_like(ids), torch.randn(1, 1, 14))
    assert actions.shape == (1, 1, 16, 14)


@pytest.mark.skipif(not (ALOHA_XML.is_file() or ALT_XML.is_file()), reason="ALOHA XML missing")
def test_simulation_bc_loader_and_epoch_visualizer(tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/cosmo2-tokenizer")
    loader = build_simulation_bc_dataloader(
        batch_size=1,
        tokenizer=tokenizer,
        img_size=64,
        max_seq_len=160,
        max_samples=2,
        num_sample_frames=3,
        num_predict_frames=2,
        action_tokens=False,
    )
    batch = next(iter(loader))
    assert batch["images"].shape == (1, 3, 3, 64, 64)
    assert batch["actions"].shape == (1, 16, 14)
    assert batch["action_mask"].sum() == 16

    model, _ = _tiny_vla()
    written = EpochVisualizer(gif_width=480, rollout_steps=6, max_new_tokens=4).render_epoch(
        tmp_path,
        epoch=1,
        global_step=2,
        model=model,
        tokenizer=tokenizer,
        batch=batch,
        device="cpu",
    )
    names = {p.name for p in written}
    assert {"quadrant.gif", "rollout_model_view.gif", "rollout_task.gif"} <= names


@pytest.mark.skipif(not (ALOHA_XML.is_file() or ALT_XML.is_file()), reason="ALOHA XML missing")
def test_bimanual_actor_renders_three_default_gifs(tmp_path):
    from Halo_VLA.rl.policy.actor import Actor
    from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
    from Halo_VLA.simulation.config.env_config import EnvConfig
    from Halo_VLA.simulation.config.scene_config import SceneConfig

    actor = Actor(BimanualEnv.OBS_DIM, BimanualEnv.ACT_DIM)
    bc_actor = Actor(BimanualEnv.OBS_DIM, BimanualEnv.ACT_DIM)
    written = EpochVisualizer(gif_width=480).render_bimanual_actor(
        tmp_path,
        actor,
        SceneConfig(),
        EnvConfig(),
        bc_actor=bc_actor,
        max_steps=8,
        every=2,
        model_name="Test PPO",
    )
    names = {p.name for p in written}
    assert {"quadrant.gif", "rollout_model_view.gif", "rollout_task.gif"} <= names
    for gif in written:
        assert gif.is_file() and gif.stat().st_size > 0
    from PIL import Image

    with Image.open(tmp_path / "rollout_task.gif") as task_gif:
        # 2x2 4-quadrant TaskFilm is taller than it is wide (upper BC row + bottom RL row).
        assert task_gif.height > task_gif.width
