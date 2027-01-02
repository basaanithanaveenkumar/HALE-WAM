"""Unit tests for AttentionRolloutVideo multi-view post-training attention video generation."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.visualization.attention_rollout_video import AttentionRolloutVideo


class _FakeTok:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "pick up the orange bar and move it to the goal stand"


def _tiny_model(img_size: int = 64, num_cameras: int = 2) -> tuple[NavikVLM, NavikVLMConfig]:
    torch.manual_seed(0)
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
        world_model_targets=("rgb",),
        num_cameras=num_cameras,
        world_model_num_cameras=1,
        action_dim=14,
        state_dim=14,
        action_chunk_size=4,
        state_hidden_dims=(32, 64),
        flow_hidden_dim=64,
        flow_time_embed_dim=32,
        gradient_checkpointing=False,
    )
    return NavikVLM(cfg), cfg


def test_attention_rollout_video_renders_multiview_gif(tmp_path: Path) -> None:
    img_size = 64
    model, cfg = _tiny_model(img_size=img_size, num_cameras=2)
    batch = {
        "images": torch.randn(1, 4, 3, img_size, img_size),  # 2 cameras x 2 timesteps
        "input_ids": torch.tensor([[2, 3, cfg.state_token_id, cfg.action_token_id]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "states": torch.zeros(1, 1, 14),
    }

    gif_path = AttentionRolloutVideo(fps=2).render(
        tmp_path,
        model=model,
        tokenizer=_FakeTok(),
        batch=batch,
        stage_label="after_midtrain",
        dataset="simulation_bc",
    )
    assert gif_path is not None and gif_path.is_file()

    reader = imageio.get_reader(str(gif_path))
    assert reader.get_length() == 2
    first = reader.get_data(0)
    # 2x3 grid per camera view (width = 3*W, height padded to multiple of 16).
    expected_w = 3 * img_size
    expected_raw_h = AttentionRolloutVideo.BANNER_H + 2 * 2 * (AttentionRolloutVideo.COL_HEADER_H + img_size)
    assert first.shape[1] == expected_w
    assert first.shape[0] == expected_raw_h + ((16 - (expected_raw_h % 16)) % 16)


def test_attention_rollout_video_renders_full_episode_frames(tmp_path: Path) -> None:
    img_size = 64
    model, _ = _tiny_model(img_size=img_size, num_cameras=1)
    episode = [np.full((img_size, img_size, 3), i * 15, dtype=np.uint8) for i in range(12)]
    gif_path = AttentionRolloutVideo(fps=6).render(
        tmp_path,
        model=model,
        episode_frames=episode,
        instruction="Full episode test task",
        frame_stride=1,
        stage_label="PRETRAIN",
        dataset="master_pretrain_mix",
    )
    assert gif_path is not None and gif_path.is_file()
    reader = imageio.get_reader(str(gif_path))
    assert reader.get_length() == 12
    assert reader.get_data(0).shape[1] == 3 * img_size


def test_attention_rollout_video_nonsquare_episode_resizes_for_attention(tmp_path: Path) -> None:
    model, _ = _tiny_model(img_size=64, num_cameras=1)
    h, w = 120, 160
    rng = np.random.default_rng(7)
    episode = [rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8) for _ in range(3)]
    gif_path = AttentionRolloutVideo(fps=4).render(
        tmp_path,
        model=model,
        episode_frames=episode,
        instruction="Non-square aspect ratio test",
        frame_stride=1,
        stage_label="PRETRAIN",
        dataset="airbot_mmk2",
    )
    assert gif_path is not None and gif_path.is_file()
    first = imageio.get_reader(str(gif_path)).get_data(0)
    y0 = AttentionRolloutVideo.BANNER_H + AttentionRolloutVideo.COL_HEADER_H
    raw_panel = first[y0 : y0 + h, 0:w].astype(np.float32)
    attn_panel = first[y0 : y0 + h, w : 2 * w].astype(np.float32)
    # Non-uniform heatmap overlay differs spatially from the raw RGB image.
    diff = np.abs(attn_panel - raw_panel).mean(axis=-1)
    assert float(diff.std()) > 1.0
