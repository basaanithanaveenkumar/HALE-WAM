"""Section 9.3 sequential parity, registry, and recipe tests for the migrated models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.nodes.checkpoint_key_mapper import CheckpointKeyMapper
from Navik_VLA.core.nodes.graph_module import GraphModule
from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.core.pipeline.pipeline_runner import PipelineRunner
from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader
from Navik_VLA.core.registry import BLOCKS, MODELS
from Navik_VLA.nn.models.backbones.dit import DiT
from Navik_VLA.nn.models.backbones.vision_transformer import VisTransformer

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "configs" / "models"
RECIPES_DIR = REPO_ROOT / "configs" / "recipes"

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
        assert seq_name in seq_params, f"Missing mapped parameter: {seq_name}"
        actual_grad = seq_params[seq_name].grad
        assert actual_grad is not None, f"Missing gradient for {seq_name}"
        assert torch.allclose(actual_grad, expected_grad, atol=atol), (
            f"Gradient diff for {seq_name}: {(actual_grad - expected_grad).abs().max().item()}"
        )


def _extract_tensor_outputs(raw: Any) -> list[torch.Tensor]:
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


def test_section9_registries_populated() -> None:
    """All migrated models and blocks are registered in MODELS and BLOCKS."""
    NodeGraphBuilder()._ensure_registries_loaded()

    for model_name in (
        "vis_transformer",
        "dit",
        "rgb_frame_predictor",
        "ouro_backbone",
        "navik_vlm",
    ):
        assert model_name in MODELS, f"Missing model in MODELS: {model_name}"
        assert MODELS.get(model_name) is not None

    for block_name in (
        "dit_block",
        "state_encoder",
        "lm_head",
        "flow_action_decoder",
    ):
        assert block_name in BLOCKS, f"Missing block in BLOCKS: {block_name}"
        assert BLOCKS.get(block_name) is not None


def test_all_models_build_as_section93_graph_modules() -> None:
    """All 7 configs/models/*.yaml build as Section 9.3 GraphModule instances."""
    builder = NodeGraphBuilder()
    for filename in ALL_MODEL_YAMLS:
        model = builder.build_model(MODELS_DIR / filename, attach_hooks=True)
        assert isinstance(model, GraphModule), f"{filename} did not build as GraphModule"


def test_vis_transformer_section9_parity() -> None:
    """vis_transformer.yaml builds a GraphModule with bit-exact VisTransformer parity."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "vis_transformer.yaml"

    built_hooked = builder.build_model(yaml_path, attach_hooks=True)
    built_plain = builder.build_model(yaml_path, attach_hooks=False)
    assert isinstance(built_hooked, GraphModule)
    assert isinstance(built_plain, GraphModule)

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
    built_hooked.load_state_dict(mapped_sd, strict=True)
    built_plain.load_state_dict(mapped_sd, strict=True)
    ref.eval()
    built_hooked.eval()
    built_plain.eval()

    torch.manual_seed(10)
    x_ref = torch.randn(2, 3, 32, 32, requires_grad=True)
    x_hooked = x_ref.detach().clone().requires_grad_(True)
    x_plain = x_ref.detach().clone().requires_grad_(True)

    out_ref = ref(x_ref)
    raw_hooked = built_hooked(x_hooked)
    raw_plain = built_plain(x_plain)
    out_hooked = raw_hooked["tokens"] if isinstance(raw_hooked, dict) else raw_hooked
    out_plain = raw_plain["tokens"] if isinstance(raw_plain, dict) else raw_plain

    assert (out_hooked - out_ref).abs().max().item() == 0.0
    assert (out_hooked - out_plain).abs().max().item() == 0.0

    out_ref.sum().backward()
    out_hooked.sum().backward()
    assert torch.allclose(x_hooked.grad, x_ref.grad, atol=1e-6)
    _assert_mapped_grad_parity("vis_transformer", built_hooked, ref, atol=1e-6)


def test_dit_section9_parity() -> None:
    """dit.yaml builds a GraphModule with bit-exact DiT parity and hook non-interference."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "dit.yaml"
    tiny_cfg = _make_tiny_config()

    built_hooked = builder.build_model(yaml_path, attach_hooks=True)
    built_plain = builder.build_model(yaml_path, attach_hooks=False)
    assert isinstance(built_hooked, GraphModule)
    assert isinstance(built_plain, GraphModule)

    ref = DiT(tiny_cfg)
    mapped_sd = CheckpointKeyMapper.map_state_dict("dit", ref.state_dict())
    built_hooked.load_state_dict(mapped_sd, strict=True)
    built_plain.load_state_dict(mapped_sd, strict=True)
    ref.eval()
    built_hooked.eval()
    built_plain.eval()

    torch.manual_seed(20)
    x_ref = torch.randn(2, 3, 16, 16, requires_grad=True)
    x_hooked = x_ref.detach().clone().requires_grad_(True)
    x_plain = x_ref.detach().clone().requires_grad_(True)
    t = torch.tensor([0.25, 0.75], dtype=torch.float32)
    context = torch.randn(2, 32)

    out_ref = ref(x_ref, t, context=context)
    raw_hooked = built_hooked(x=x_hooked, t=t, context=context)
    raw_plain = built_plain(x=x_plain, t=t, context=context)
    out_hooked = raw_hooked["velocity"] if isinstance(raw_hooked, dict) else raw_hooked
    out_plain = raw_plain["velocity"] if isinstance(raw_plain, dict) else raw_plain

    assert (out_hooked - out_ref).abs().max().item() == 0.0
    assert (out_hooked - out_plain).abs().max().item() == 0.0

    out_ref.sum().backward()
    out_hooked.sum().backward()
    assert torch.allclose(x_hooked.grad, x_ref.grad, atol=1e-6)
    _assert_mapped_grad_parity("dit", built_hooked, ref, atol=1e-6)


def test_rgb_frame_predictor_section9_forward_and_gradients() -> None:
    """rgb_frame_predictor.yaml builds a sequential GraphModule with finite forward/backward."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "rgb_frame_predictor.yaml"
    model = builder.build_model(yaml_path, attach_hooks=True)
    assert isinstance(model, GraphModule)

    inputs = _build_tiny_inputs_from_yaml(yaml_path, seed=30)
    raw = model(**inputs)
    outs = _extract_tensor_outputs(raw)
    assert len(outs) >= 1
    for tensor in outs:
        assert torch.isfinite(tensor).all()

    sum(t.sum() for t in outs).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_ouro_looped_section9_forward_and_gradients() -> None:
    """ouro_looped.yaml builds a looped GraphModule with finite forward and gradients."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "ouro_looped.yaml"
    spec = builder.load_and_validate(yaml_path)
    model = builder.build_model(spec, attach_hooks=True)
    assert isinstance(model, GraphModule)

    torch.manual_seed(40)
    x = torch.randn(2, 5, 32, requires_grad=True)
    raw = model(x)
    out = raw["tokens"] if isinstance(raw, dict) else raw

    assert out.shape == (2, 5, 32)
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0


def test_navik_vlm_section9_forward_and_gradients() -> None:
    """navik_vlm.yaml builds a sequential GraphModule with finite forward and gradients."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "navik_vlm.yaml"
    model = builder.build_model(yaml_path, attach_hooks=True)
    assert isinstance(model, GraphModule)

    inputs = _build_tiny_inputs_from_yaml(yaml_path, seed=50)
    raw = model(**inputs)
    outs = _extract_tensor_outputs(raw)
    assert len(outs) >= 1
    for tensor in outs:
        assert torch.isfinite(tensor).all()

    sum(t.sum() for t in outs).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_ouro_looped_prototype_recipe_runs(tmp_path: Path) -> None:
    """RecipeLoader loads ouro_looped_prototype.yaml and PipelineRunner writes logs."""
    recipe_path = RECIPES_DIR / "ouro_looped_prototype.yaml"
    loader = RecipeLoader()
    recipe = loader.load(recipe_path)

    runner = PipelineRunner(recipe, output_root=tmp_path)
    runner.run()

    train_logs = list(tmp_path.rglob("train.log"))
    resolved_recipes = list(tmp_path.rglob("resolved_recipe.yaml"))
    assert len(train_logs) >= 1, f"No train.log written under {tmp_path}"
    assert len(resolved_recipes) >= 1, f"No resolved_recipe.yaml written under {tmp_path}"
