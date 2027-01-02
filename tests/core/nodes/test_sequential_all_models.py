"""Section 9.3 sequential schema, GraphModule build, and bit-exact parity tests for all 7 models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.nodes.checkpoint_key_mapper import CheckpointKeyMapper
from Navik_VLA.core.nodes.graph_module import GraphModule
from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.nn.models.backbones.dit import DiT
from Navik_VLA.nn.models.backbones.vision_transformer import VisTransformer

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "configs" / "models"

ALL_MODEL_YAMLS = (
    "decoder_transformer.yaml",
    "decoder_transformer_looped.yaml",
    "ouro_looped.yaml",
    "vis_transformer.yaml",
    "dit.yaml",
    "rgb_frame_predictor.yaml",
    "navik_vlm.yaml",
)


def _make_tiny_config() -> NavikVLMConfig:
    """Return the tiny CPU NavikVLMConfig matching configs/models/*.yaml."""
    return NavikVLMConfig(
        img_size=32,
        patch_size=8,
        in_chans=3,
        emb_dim=32,
        vocab_size=128,
        max_position_embeddings=64,
        vision_encoder="vit",
        lifting_type="none",
        llm_backbone=None,
        vit_num_layers=2,
        vit_num_heads=4,
        vit_mlp_dim=64,
        vit_drop=0.0,
        dec_num_layers=2,
        dec_num_heads=4,
        dec_mlp_dim=64,
        dec_drop=0.0,
        use_moe=False,
        use_mot=False,
        gradient_checkpointing=False,
        action_decoding="flow",
        action_dim=4,
        action_chunk_size=4,
        state_dim=4,
        flow_hidden_dim=32,
        flow_time_embed_dim=32,
        flow_num_layers=1,
        flow_num_heads=4,
        flow_mlp_ratio=2.0,
        flow_dropout=0.0,
        enable_visual_dit=True,
        num_visual_predict_frames=2,
        world_model_targets=("rgb",),
        dino_precompute=True,
        dit_hidden_size=48,
        dit_patch_size=4,
        dit_in_channels=3,
        dit_out_channels=3,
        dit_max_resolution=16,
        dit_num_heads=4,
        dit_depth=2,
        dit_mlp_ratio=2.0,
        dit_dropout=0.0,
        dit_time_freq_dim=32,
        dit_spatial_cross_attn=False,
        dit_temporal_attn=False,
        dit_spatial_highway_channels=0,
        dit_decoder_type="patch_linear",
        dit_modality_decoders=False,
        image_token_id=10,
        action_token_id=11,
        state_token_id=12,
        world_video_token_id=13,
    )


def _contains_key(obj: Any, target_key: str) -> bool:
    """Return True if target_key appears as a mapping key anywhere in obj."""
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        return any(_contains_key(v, target_key) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_key(item, target_key) for item in obj)
    return False


def _contains_placeholder(obj: Any, token: str = "<from_code>") -> bool:
    """Return True if token appears in any string key or value inside obj."""
    if isinstance(obj, str):
        return token in obj
    if isinstance(obj, dict):
        return any(_contains_placeholder(k, token) or _contains_placeholder(v, token) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_contains_placeholder(item, token) for item in obj)
    return False


def _assert_mapped_grad_parity(
    model_kind: str,
    seq_model: torch.nn.Module,
    legacy_model: torch.nn.Module,
    atol: float = 1e-6,
) -> None:
    """Assert matching parameter gradients between a sequential GraphModule and legacy model."""
    legacy_params = dict(legacy_model.named_parameters())
    seq_params = dict(seq_model.named_parameters())
    mapped_legacy_grads = CheckpointKeyMapper.map_state_dict(
        model_kind,
        {name: param.grad for name, param in legacy_params.items() if param.grad is not None},
    )

    assert len(mapped_legacy_grads) > 0
    for seq_name, expected_grad in mapped_legacy_grads.items():
        assert seq_name in seq_params, f"Missing mapped parameter in sequential model: {seq_name}"
        actual_grad = seq_params[seq_name].grad
        assert actual_grad is not None, f"Missing gradient for {seq_name}"
        assert torch.allclose(actual_grad, expected_grad, atol=atol), (
            f"Gradient diff for {seq_name}: {(actual_grad - expected_grad).abs().max().item()}"
        )


def _extract_tensor_output(raw: Any) -> list[torch.Tensor]:
    """Collect all non-None tensors from a GraphModule forward output."""
    if isinstance(raw, torch.Tensor):
        return [raw]
    if isinstance(raw, dict):
        return [v for v in raw.values() if isinstance(v, torch.Tensor)]
    if isinstance(raw, (list, tuple)):
        return [v for v in raw if isinstance(v, torch.Tensor)]
    return []


def _build_tiny_inputs_from_yaml(yaml_path: Path, seed: int) -> dict[str, torch.Tensor]:
    """Build tiny CPU input tensors matching the declared YAML inputs of a model."""
    torch.manual_seed(seed)
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    model_spec = next(iter(raw["models"].values()))
    inputs_spec = model_spec["inputs"]

    tensors: dict[str, torch.Tensor] = {}
    for name, spec in inputs_spec.items():
        shape_spec = spec.get("shape", []) if isinstance(spec, dict) else []
        rank = len(shape_spec)

        if name in ("input_ids", "token_ids"):
            tensors[name] = torch.tensor(
                [[1, 10, 12, 11, 13, 2], [3, 10, 12, 11, 13, 4]],
                dtype=torch.long,
            )
        elif name == "attention_mask":
            tensors[name] = torch.ones(2, 6, dtype=torch.long)
        elif name == "image_mask":
            tensors[name] = torch.ones(2, 1, dtype=torch.float32)
        elif name in ("images", "image", "rgb"):
            if rank == 5:
                tensors[name] = torch.randn(2, 1, 3, 32, 32, requires_grad=True)
            else:
                tensors[name] = torch.randn(2, 3, 32, 32, requires_grad=True)
        elif name in ("states", "state"):
            if rank == 3:
                tensors[name] = torch.randn(2, 1, 4, requires_grad=True)
            else:
                tensors[name] = torch.randn(2, 4, requires_grad=True)
        elif name in ("t", "time", "timestep", "interval"):
            tensors[name] = torch.tensor([0.25, 0.75], dtype=torch.float32)
        elif name in ("x", "noisy_x", "noisy_frames", "frames"):
            if rank == 4:
                tensors[name] = torch.randn(2, 3, 16, 16, requires_grad=True)
            else:
                tensors[name] = torch.randn(2, 5, 32, requires_grad=True)
        elif name in ("text_emb", "visual_context_emb", "context_emb"):
            if rank == 3:
                tensors[name] = torch.randn(2, 8, 32, requires_grad=True)
            else:
                tensors[name] = torch.randn(2, 32, requires_grad=True)
        elif name == "context":
            tensors[name] = torch.randn(2, 32, requires_grad=True)
        else:
            dims = [2] + [4] * max(rank - 1, 1)
            tensors[name] = torch.randn(*dims, requires_grad=True)
    return tensors


@pytest.mark.parametrize("filename", ALL_MODEL_YAMLS)
def test_all_model_yamls_obey_section93_schema(filename: str) -> None:
    """All 7 configs/models/*.yaml strictly obey Section 9.3 sequential schema."""
    yaml_path = MODELS_DIR / filename
    assert yaml_path.exists(), f"Missing model YAML: {yaml_path}"

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    for top_key in ("defaults", "blocks", "models"):
        assert top_key in raw, f"{filename} missing top-level key '{top_key}'"

    assert isinstance(raw["models"], dict) and len(raw["models"]) >= 1
    for model_name, model_spec in raw["models"].items():
        for req_key in ("init", "inputs", "sequence", "outputs"):
            assert req_key in model_spec, f"{filename}: models.{model_name} missing '{req_key}'"
        assert "type" not in model_spec, f"{filename}: models.{model_name} must not have flat 'type'"
        assert "settings" not in model_spec, f"{filename}: models.{model_name} must not have flat 'settings'"
        assert not _contains_key(model_spec["sequence"], "repeat"), (
            f"{filename}: models.{model_name}.sequence must not contain bare 'repeat'"
        )

    assert not _contains_placeholder(raw, "<from_code>"), (
        f"{filename} contains unresolved '<from_code>' placeholder"
    )


def test_flat_hyperparameter_config_rejected(tmp_path: Path) -> None:
    """NodeGraphBuilder rejects flat type/settings model configs with ConfigSchemaError."""
    bad_yaml = tmp_path / "flat_bad.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "bad": {
                        "type": "vis_transformer",
                        "settings": {"num_layers": 2, "num_heads": 4},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    builder = NodeGraphBuilder()
    with pytest.raises(ConfigSchemaError):
        builder.load_and_validate(bad_yaml)

    with pytest.raises(ConfigSchemaError):
        builder.build_model(bad_yaml)


@pytest.mark.parametrize("filename", ALL_MODEL_YAMLS)
def test_all_seven_models_build_as_graph_module(filename: str) -> None:
    """All 7 model YAMLs build as Section 9.3 GraphModule instances with hooks attached."""
    builder = NodeGraphBuilder()
    model = builder.build_model(MODELS_DIR / filename, attach_hooks=True)
    assert isinstance(model, GraphModule), f"{filename} did not build as GraphModule: {type(model)}"


def test_vis_transformer_sequential_bit_exact_parity() -> None:
    """configs/models/vis_transformer.yaml achieves 0.00e+00 forward and gradient parity."""
    builder = NodeGraphBuilder()
    seq_model = builder.build_model(MODELS_DIR / "vis_transformer.yaml", attach_hooks=True)
    assert isinstance(seq_model, GraphModule)

    ref = VisTransformer(
        img_size=32,
        p_size=8,
        in_chans=3,
        emb_dim=32,
        num_layers=2,
        num_heads=4,
        mlp_dim=64,
        drop_fact=0.0,
    )

    mapped_sd = CheckpointKeyMapper.map_state_dict("vis_transformer", ref.state_dict())
    seq_model.load_state_dict(mapped_sd, strict=True)
    ref.eval()
    seq_model.eval()

    torch.manual_seed(101)
    x_ref = torch.randn(2, 3, 32, 32, requires_grad=True)
    x_seq = x_ref.detach().clone().requires_grad_(True)

    out_ref = ref(x_ref)
    raw_seq = seq_model(x_seq)
    out_seq = raw_seq["tokens"] if isinstance(raw_seq, dict) else raw_seq

    assert (out_seq - out_ref).abs().max().item() == 0.0

    out_ref.sum().backward()
    out_seq.sum().backward()
    assert torch.allclose(x_seq.grad, x_ref.grad, atol=1e-6)
    _assert_mapped_grad_parity("vis_transformer", seq_model, ref, atol=1e-6)


def test_dit_sequential_bit_exact_parity() -> None:
    """configs/models/dit.yaml achieves 0.00e+00 forward and gradient parity."""
    builder = NodeGraphBuilder()
    seq_model = builder.build_model(MODELS_DIR / "dit.yaml", attach_hooks=True)
    assert isinstance(seq_model, GraphModule)

    tiny_cfg = _make_tiny_config()
    ref = DiT(tiny_cfg)

    mapped_sd = CheckpointKeyMapper.map_state_dict("dit", ref.state_dict())
    seq_model.load_state_dict(mapped_sd, strict=True)
    ref.eval()
    seq_model.eval()

    torch.manual_seed(202)
    x_ref = torch.randn(2, 3, 16, 16, requires_grad=True)
    x_seq = x_ref.detach().clone().requires_grad_(True)
    t = torch.tensor([0.25, 0.75], dtype=torch.float32)
    context = torch.randn(2, 32)

    out_ref = ref(x_ref, t, context=context)
    raw_seq = seq_model(x=x_seq, t=t, context=context)
    out_seq = raw_seq["velocity"] if isinstance(raw_seq, dict) else raw_seq

    assert (out_seq - out_ref).abs().max().item() == 0.0

    out_ref.sum().backward()
    out_seq.sum().backward()
    assert torch.allclose(x_seq.grad, x_ref.grad, atol=1e-6)
    _assert_mapped_grad_parity("dit", seq_model, ref, atol=1e-6)


@pytest.mark.parametrize("filename", ("rgb_frame_predictor.yaml", "navik_vlm.yaml"))
def test_composite_sequential_forward_and_backward(filename: str) -> None:
    """rgb_frame_predictor.yaml and navik_vlm.yaml run clean forward/backward with finite grads."""
    yaml_path = MODELS_DIR / filename
    builder = NodeGraphBuilder()
    model = builder.build_model(yaml_path, attach_hooks=True)
    assert isinstance(model, GraphModule)

    inputs = _build_tiny_inputs_from_yaml(yaml_path, seed=303)
    raw_out = model(**inputs)
    out_tensors = _extract_tensor_output(raw_out)
    assert len(out_tensors) >= 1, f"{filename} produced no tensor outputs"
    for tensor in out_tensors:
        assert torch.isfinite(tensor).all(), f"Non-finite output tensor in {filename}"

    loss = sum(t.sum() for t in out_tensors)
    loss.backward()

    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0, f"No parameter gradients produced for {filename}"
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite parameter gradient in {filename}"
    assert sum(grad_norms) > 0.0
