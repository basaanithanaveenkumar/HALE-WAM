"""Tests for simulation BC dataset, per-epoch 3-GIF visualizer, and inference latency wrapper."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.metrics.performance.inference_vla_wrapper import InferenceNavikVLMWrapper
from Navik_VLA.metrics.diagnostics.param_count import log_module_parameters
from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer

ROOT = Path(__file__).resolve().parents[3]
ALOHA_XML = ROOT / "mujoco_menagerie" / "aloha" / "scene.xml"
ALT_XML = ROOT / "ext_pkgs" / "mujoco_menagerie" / "aloha" / "scene.xml"


def _tiny_vla() -> tuple[NavikVLM, NavikVLMConfig]:
    cfg = NavikVLMConfig(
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
    return NavikVLM(cfg).eval(), cfg


def test_inference_wrapper_and_parameter_summary():
    model, cfg = _tiny_vla()
    stats = log_module_parameters(model, model_name="TinyVLA")
    assert "non_trainable" in stats["TOTAL"]
    assert stats["TOTAL"]["total"] == stats["TOTAL"]["trainable"] + stats["TOTAL"]["non_trainable"]

    wrapper = InferenceNavikVLMWrapper(model, include_world_model=False)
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
    from Navik_VLA.rl.policy.actor import Actor
    from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
    from Navik_VLA.simulation.config.env_config import EnvConfig
    from Navik_VLA.simulation.config.scene_config import SceneConfig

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


@pytest.mark.skipif(not (ALOHA_XML.is_file() or ALT_XML.is_file()), reason="ALOHA XML missing")
def test_pretrain_epoch_visualizer_renders_quadrant_and_2x2_rollouts_without_action_tokens(tmp_path):
    """Pretraining batches have no <halo_action> tokens; every epoch still gets all 3 GIFs cleanly."""
    from PIL import Image
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/cosmo2-tokenizer")
    model, cfg = _tiny_vla()
    prompt = "<|im_start|>user\n<image> <image> <image> <state> Sort beads.<|im_end|>\n<|im_start|>assistant\n<halo_world_video><|im_end|>"
    enc = tokenizer(prompt, return_tensors="pt")
    batch = {
        "images": torch.randn(1, 3, 3, 64, 64),
        "image_mask": torch.ones(1, 3, dtype=torch.long),
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "states": torch.zeros(1, 1, cfg.state_dim),
        "actions": torch.zeros(1, cfg.action_chunk_size, cfg.action_dim),
        "action_mask": torch.zeros(1, cfg.action_chunk_size, dtype=torch.long),
        "future_frames": torch.randn(1, 2, 3, 64, 64),
    }
    viz = EpochVisualizer(gif_width=480, rollout_steps=6, max_new_tokens=4)
    viz.capture_baseline(model=model, tokenizer=tokenizer, device="cpu", model_name="PretrainInit")
    written = viz.render_epoch(
        tmp_path,
        epoch=1,
        global_step=4,
        model=model,
        tokenizer=tokenizer,
        batch=batch,
        device="cpu",
        stage_label="PRETRAIN",
    )
    names = {p.name for p in written}
    assert {"quadrant.gif", "rollout_model_view.gif", "rollout_task.gif"} <= names
    with Image.open(tmp_path / "rollout_model_view.gif") as mv_gif:
        assert mv_gif.width > mv_gif.height  # 4-panel Policy rollout (1280x960 scaled)
        assert getattr(mv_gif, "n_frames", 1) > 1
    with Image.open(tmp_path / "rollout_task.gif") as task_gif:
        assert task_gif.height > task_gif.width  # 2x2 Before-vs-After Pretrain comparison
        assert getattr(task_gif, "n_frames", 1) > 1
    with Image.open(tmp_path / "quadrant.gif") as q_gif:
        assert getattr(q_gif, "n_frames", 1) > 1


@pytest.mark.skipif(not (ALOHA_XML.is_file() or ALT_XML.is_file()), reason="ALOHA XML missing")
def test_pretrain_depth_world_model_animates_all_three_gifs(tmp_path):
    """Depth world model pretraining animates quadrant, model view, and 2x2 task rollouts."""
    from PIL import Image
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/cosmo2-tokenizer")
    cfg = NavikVLMConfig(
        emb_dim=64,
        img_size=32,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        enable_visual_dit=True,
        world_model_targets=("depth",),
        dit_hidden_size=64,
        dit_depth=1,
        dit_num_heads=4,
        dit_patch_size=8,
        dit_num_sample_steps=2,
        num_visual_predict_frames=2,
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
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<image>", "<state>", "<halo_action>", "<halo_world_video>"]}
    )
    cfg.image_token_id = tokenizer.convert_tokens_to_ids("<image>")
    cfg.state_token_id = tokenizer.convert_tokens_to_ids("<state>")
    cfg.action_token_id = tokenizer.convert_tokens_to_ids("<halo_action>")
    cfg.world_video_token_id = tokenizer.convert_tokens_to_ids("<halo_world_video>")
    cfg.vocab_size = max(cfg.vocab_size, len(tokenizer))
    model = NavikVLM(cfg).eval()
    prompt = "<|im_start|>user\n<image> <image> <image> <state> Sort beads.<|im_end|>\n<|im_start|>assistant\n<halo_world_video><|im_end|>"
    enc = tokenizer(prompt, return_tensors="pt")
    batch = {
        "images": torch.randn(1, 3, 3, 32, 32),
        "image_mask": torch.ones(1, 3, dtype=torch.long),
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "states": torch.zeros(1, 1, cfg.state_dim),
        "actions": torch.zeros(1, cfg.action_chunk_size, cfg.action_dim),
        "action_mask": torch.zeros(1, cfg.action_chunk_size, dtype=torch.long),
        "future_geometry": torch.zeros(1, 2, 4, 32, 32),
    }
    viz = EpochVisualizer(gif_width=480, rollout_steps=6, max_new_tokens=4)
    viz.capture_baseline(model=model, tokenizer=tokenizer, device="cpu", model_name="PretrainDepth")
    written = viz.render_epoch(
        tmp_path,
        epoch=1,
        global_step=4,
        model=model,
        tokenizer=tokenizer,
        batch=batch,
        device="cpu",
        stage_label="PRETRAIN",
    )
    assert {"quadrant.gif", "rollout_model_view.gif", "rollout_task.gif"} <= {p.name for p in written}
    for name in ("quadrant.gif", "rollout_model_view.gif", "rollout_task.gif"):
        with Image.open(tmp_path / name) as gif:
            assert getattr(gif, "n_frames", 1) > 1, f"{name} is not animated"
