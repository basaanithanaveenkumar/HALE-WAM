"""Unit tests for CheckpointKeyMapper bidirectional legacy <-> Section 9.3 key mapping."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.nodes.checkpoint_key_mapper import CheckpointKeyMapper


def _assert_round_trip(model_kind: str, legacy_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map legacy_sd -> seq_sd -> restored_sd and assert exact key/tensor round-trip."""
    seq_sd = CheckpointKeyMapper.map_state_dict(model_kind, legacy_sd)
    restored_sd = CheckpointKeyMapper.unmap_state_dict(model_kind, seq_sd)

    assert set(restored_sd.keys()) == set(legacy_sd.keys())
    for key, orig_tensor in legacy_sd.items():
        assert torch.equal(restored_sd[key], orig_tensor), f"Tensor mismatch after round-trip for {key}"
    return seq_sd


def test_supported_models_tuple() -> None:
    """SUPPORTED_MODELS exposes the exact 4 migrated Section 9.3 model kinds."""
    assert CheckpointKeyMapper.SUPPORTED_MODELS == (
        "vis_transformer",
        "dit",
        "rgb_frame_predictor",
        "navik_vlm",
    )


def test_vis_transformer_round_trip() -> None:
    """vis_transformer keys map to Section 9.3 sequential keys and unmap identically."""
    torch.manual_seed(1)
    legacy_sd = {
        "pos_embed": torch.randn(1, 16, 32),
        "patch_emb.proj.weight": torch.randn(32, 3, 8, 8),
        "patch_emb.proj.bias": torch.randn(32),
        "lay_norm.weight": torch.randn(32),
        "lay_norm.bias": torch.randn(32),
        "transformer.0.norm1.weight": torch.randn(32),
        "transformer.1.mlp.fc1.weight": torch.randn(64, 32),
    }

    seq_sd = _assert_round_trip("vis_transformer", legacy_sd)

    assert "patch_pos.pos_embed" in seq_sd
    assert "patch_pos.patch_emb.proj.weight" in seq_sd
    assert "output_norm.norm.weight" in seq_sd
    assert "layers.0.norm1.weight" in seq_sd
    assert "layers.1.mlp.fc1.weight" in seq_sd


def test_dit_round_trip() -> None:
    """dit keys map to Section 9.3 sequential keys and unmap identically."""
    torch.manual_seed(2)
    legacy_sd = {
        "pos_embed": torch.randn(1, 16, 48),
        "patch_embed.weight": torch.randn(48, 3, 4, 4),
        "time_embed.mlp.0.weight": torch.randn(48, 32),
        "interval_embed.mlp.0.weight": torch.randn(48, 32),
        "context_embed.weight": torch.randn(48, 32),
        "context_gate.weight": torch.randn(48, 48),
        "blocks.0.norm1.weight": torch.randn(48),
        "final_norm.weight": torch.randn(48),
        "unpatch_embed.weight": torch.randn(48, 48),
    }

    seq_sd = _assert_round_trip("dit", legacy_sd)

    assert "patch_embed.pos_embed" in seq_sd
    assert "patch_embed.patch_embed.weight" in seq_sd
    assert "cond.time_embed.mlp.0.weight" in seq_sd
    assert "cond.interval_embed.mlp.0.weight" in seq_sd
    assert "cond.context_embed.weight" in seq_sd
    assert "cond.context_gate.weight" in seq_sd
    assert "blocks.0.norm1.weight" in seq_sd
    assert "head.final_norm.weight" in seq_sd
    assert "head.unpatch_embed.weight" in seq_sd


def test_rgb_frame_predictor_round_trip() -> None:
    """rgb_frame_predictor keys map to Section 9.3 sequential keys and unmap identically."""
    torch.manual_seed(3)
    legacy_sd = {
        "world_action_tokens": torch.randn(1, 2, 32),
        "cfg_null_context": torch.randn(1, 32),
        "text_action_cross_attn.in_proj_weight": torch.randn(96, 32),
        "dit_rgb.pos_embed": torch.randn(1, 16, 48),
        "dit_rgb.blocks.0.norm1.weight": torch.randn(48),
        "prior_head.weight": torch.randn(32, 32),
    }

    seq_sd = _assert_round_trip("rgb_frame_predictor", legacy_sd)

    assert "world_cond.world_action_tokens" in seq_sd
    assert "world_cond.cfg_null_context" in seq_sd
    assert "world_cond.text_action_cross_attn.in_proj_weight" in seq_sd
    assert "prior_head.weight" in seq_sd


def test_navik_vlm_round_trip() -> None:
    """navik_vlm keys map to Section 9.3 sequential keys and unmap identically."""
    torch.manual_seed(4)
    legacy_sd = {
        "vit_vision_encoder.pos_embed": torch.randn(1, 16, 32),
        "vit_vision_encoder.transformer.0.norm1.weight": torch.randn(32),
        "image_projector.weight": torch.randn(32, 32),
        "state_encoder.net.0.weight": torch.randn(32, 4),
        "token_embedding.weight": torch.randn(128, 32),
        "causal_decoder.layers.0.norm1.weight": torch.randn(32),
        "causal_decoder.norm.weight": torch.randn(32),
        "lm_head.weight": torch.randn(128, 32),
        "flow_matching_action_decoder.blocks.0.weight": torch.randn(32, 32),
        "meanflow_visual_predictor.world_action_tokens": torch.randn(1, 2, 32),
    }

    seq_sd = _assert_round_trip("navik_vlm", legacy_sd)

    assert "sequence_splice.token_embedding.weight" in seq_sd
    assert "causal_decoder.layers.0.norm1.weight" in seq_sd
    assert "causal_decoder.norm.weight" in seq_sd
    assert "lm_head.weight" in seq_sd


def test_map_checkpoint_file(tmp_path: Path) -> None:
    """map_checkpoint_file reads a .pt file, maps keys, writes dst_path, and returns Path(dst_path)."""
    torch.manual_seed(5)
    legacy_sd = {
        "pos_embed": torch.randn(1, 16, 32),
        "patch_emb.proj.weight": torch.randn(32, 3, 8, 8),
        "lay_norm.weight": torch.randn(32),
        "transformer.0.norm1.weight": torch.randn(32),
    }
    src_path = tmp_path / "legacy_vit.pt"
    dst_path = tmp_path / "mapped_vit.pt"
    torch.save(legacy_sd, src_path)

    returned = CheckpointKeyMapper.map_checkpoint_file("vis_transformer", src_path, dst_path)

    assert returned == Path(dst_path)
    assert dst_path.exists()

    loaded = torch.load(dst_path, map_location="cpu", weights_only=True)
    expected = CheckpointKeyMapper.map_state_dict("vis_transformer", legacy_sd)
    assert set(loaded.keys()) == set(expected.keys())
    for key, expected_tensor in expected.items():
        assert torch.equal(loaded[key], expected_tensor)


def test_unknown_model_kind_raises_config_schema_error(tmp_path: Path) -> None:
    """Unknown model_kind raises ConfigSchemaError across all mapper methods."""
    dummy_sd = {"weight": torch.randn(2, 2)}

    with pytest.raises(ConfigSchemaError):
        CheckpointKeyMapper.map_state_dict("unknown_model", dummy_sd)

    with pytest.raises(ConfigSchemaError):
        CheckpointKeyMapper.unmap_state_dict("unknown_model", dummy_sd)

    src_path = tmp_path / "dummy.pt"
    dst_path = tmp_path / "dummy_out.pt"
    torch.save(dummy_sd, src_path)
    with pytest.raises(ConfigSchemaError):
        CheckpointKeyMapper.map_checkpoint_file("unknown_model", src_path, dst_path)
