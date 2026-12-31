"""Section 9 parity, registry, and recipe tests for the 5 remaining migrated models."""

from __future__ import annotations

from pathlib import Path

import torch

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Halo_VLA.core.pipeline.pipeline_runner import PipelineRunner
from Halo_VLA.core.pipeline.recipe_loader import RecipeLoader
from Halo_VLA.core.registry import BLOCKS, MODELS
from Halo_VLA.nn.models.backbones.dit import DiT
from Halo_VLA.nn.models.backbones.vision_transformer import VisTransformer
from Halo_VLA.nn.models.halo_vla.halo_vlm import HaloVLM
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "configs" / "models"
RECIPES_DIR = REPO_ROOT / "configs" / "recipes"


def _make_tiny_config() -> HaloVLMConfig:
    """Return the tiny CPU HaloVLMConfig matching configs/models/*.yaml."""
    return HaloVLMConfig(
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


def _assert_grad_parity(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    atol: float = 1e-6,
) -> None:
    """Assert matching parameter gradients between two models with identical keys."""
    params_a = dict(model_a.named_parameters())
    params_b = dict(model_b.named_parameters())
    assert set(params_a.keys()) == set(params_b.keys())
    for name in params_a:
        grad_a = params_a[name].grad
        grad_b = params_b[name].grad
        if grad_a is None and grad_b is None:
            continue
        assert grad_a is not None and grad_b is not None, f"Gradient mismatch for {name}"
        assert torch.allclose(grad_a, grad_b, atol=atol), (
            f"Gradient diff for {name}: {(grad_a - grad_b).abs().max().item()}"
        )


def test_section9_registries_populated() -> None:
    """All migrated models and blocks are registered in MODELS and BLOCKS."""
    NodeGraphBuilder()._ensure_registries_loaded()

    for model_name in (
        "vis_transformer",
        "dit",
        "rgb_frame_predictor",
        "ouro_backbone",
        "halo_vlm",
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


def test_vis_transformer_section9_parity() -> None:
    """vis_transformer.yaml matches VisTransformer keys, forward, gradients, and hooks."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "vis_transformer.yaml"

    built_hooked = builder.build_model(yaml_path, attach_hooks=True)
    built_plain = builder.build_model(yaml_path, attach_hooks=False)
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

    ref_sd = ref.state_dict()
    assert len(ref_sd) == 49
    assert len(built_hooked.state_dict()) == 49
    assert list(built_hooked.state_dict().keys()) == list(ref_sd.keys())

    built_hooked.load_state_dict(ref_sd, strict=True)
    built_plain.load_state_dict(ref_sd, strict=True)
    ref.eval()
    built_hooked.eval()
    built_plain.eval()

    torch.manual_seed(10)
    x_ref = torch.randn(2, 3, 32, 32, requires_grad=True)
    x_hooked = x_ref.detach().clone().requires_grad_(True)
    x_plain = x_ref.detach().clone().requires_grad_(True)

    out_ref = ref(x_ref)
    out_hooked = built_hooked(x_hooked)
    out_plain = built_plain(x_plain)

    assert (out_hooked - out_ref).abs().max().item() == 0.0
    assert (out_hooked - out_plain).abs().max().item() == 0.0

    out_ref.sum().backward()
    out_hooked.sum().backward()
    assert torch.allclose(x_hooked.grad, x_ref.grad, atol=1e-6)
    _assert_grad_parity(built_hooked, ref, atol=1e-6)


def test_dit_section9_parity() -> None:
    """dit.yaml matches DiT keys, forward, gradients, and hook non-interference."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "dit.yaml"
    tiny_cfg = _make_tiny_config()

    built_hooked = builder.build_model(yaml_path, attach_hooks=True)
    built_plain = builder.build_model(yaml_path, attach_hooks=False)
    ref = DiT(tiny_cfg)

    ref_sd = ref.state_dict()
    assert len(ref_sd) == 37
    assert len(built_hooked.state_dict()) == 37
    assert list(built_hooked.state_dict().keys()) == list(ref_sd.keys())

    built_hooked.load_state_dict(ref_sd, strict=True)
    built_plain.load_state_dict(ref_sd, strict=True)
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
    out_hooked = built_hooked(x_hooked, t, context=context)
    out_plain = built_plain(x_plain, t, context=context)

    assert (out_hooked - out_ref).abs().max().item() == 0.0
    assert (out_hooked - out_plain).abs().max().item() == 0.0

    out_ref.sum().backward()
    out_hooked.sum().backward()
    assert torch.allclose(x_hooked.grad, x_ref.grad, atol=1e-6)
    _assert_grad_parity(built_hooked, ref, atol=1e-6)


def test_rgb_frame_predictor_section9_parity() -> None:
    """rgb_frame_predictor.yaml matches RGBFramePredictor keys and predict_future_frames."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "rgb_frame_predictor.yaml"
    tiny_cfg = _make_tiny_config()

    built = builder.build_model(yaml_path, attach_hooks=True)
    ref = RGBFramePredictor(tiny_cfg, num_predict_frames=2)

    ref_sd = ref.state_dict()
    assert len(ref_sd) == 57
    assert len(built.state_dict()) == 57
    assert list(built.state_dict().keys()) == list(ref_sd.keys())

    built.load_state_dict(ref_sd, strict=True)

    torch.manual_seed(30)
    visual_context_emb = torch.randn(2, 8, 32)

    torch.manual_seed(1234)
    pred_ref = ref.predict_future_frames(16, 16, visual_context_emb, num_frames=2, num_steps=1)

    torch.manual_seed(1234)
    pred_built = built.predict_future_frames(16, 16, visual_context_emb, num_frames=2, num_steps=1)

    assert (pred_built - pred_ref).abs().max().item() == 0.0


def test_ouro_looped_section9_forward_and_gradients() -> None:
    """ouro_looped.yaml builds a looped GraphModule with finite forward and gradients."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "ouro_looped.yaml"
    spec = builder.load_and_validate(yaml_path)
    model = builder.build_model(spec, attach_hooks=True)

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


def test_halo_vlm_section9_parity() -> None:
    """halo_vlm.yaml matches HaloVLM keys, 4-tensor forward, gradients, and hooks."""
    builder = NodeGraphBuilder()
    yaml_path = MODELS_DIR / "halo_vlm.yaml"
    tiny_cfg = _make_tiny_config()

    built_hooked = builder.build_model(yaml_path, attach_hooks=True)
    built_plain = builder.build_model(yaml_path, attach_hooks=False)
    ref = HaloVLM(tiny_cfg)

    ref_sd = ref.state_dict()
    assert len(ref_sd) == 207
    assert len(built_hooked.state_dict()) == 207
    assert list(built_hooked.state_dict().keys()) == list(ref_sd.keys())

    built_hooked.load_state_dict(ref_sd, strict=True)
    built_plain.load_state_dict(ref_sd, strict=True)
    ref.eval()
    built_hooked.eval()
    built_plain.eval()

    torch.manual_seed(50)
    images_ref = torch.randn(2, 1, 3, 32, 32, requires_grad=True)
    images_hooked = images_ref.detach().clone().requires_grad_(True)
    images_plain = images_ref.detach().clone().requires_grad_(True)
    input_ids = torch.tensor(
        [
            [1, 10, 12, 11, 13, 2],
            [3, 10, 12, 11, 13, 4],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)
    states_ref = torch.randn(2, 1, 4, requires_grad=True)
    states_hooked = states_ref.detach().clone().requires_grad_(True)
    states_plain = states_ref.detach().clone().requires_grad_(True)
    image_mask = torch.ones(2, 1, dtype=torch.float32)

    out_ref = ref(images_ref, input_ids, attention_mask, states_ref, image_mask=image_mask)
    out_hooked = built_hooked(
        images_hooked, input_ids, attention_mask, states_hooked, image_mask=image_mask
    )
    out_plain = built_plain(
        images_plain, input_ids, attention_mask, states_plain, image_mask=image_mask
    )

    assert len(out_ref) == 4
    assert len(out_hooked) == 4
    assert len(out_plain) == 4

    for idx, (t_ref, t_hooked, t_plain) in enumerate(zip(out_ref, out_hooked, out_plain)):
        assert t_ref is not None and t_hooked is not None and t_plain is not None, (
            f"Unexpected None output at index {idx}"
        )
        assert (t_hooked - t_ref).abs().max().item() == 0.0
        assert (t_hooked - t_plain).abs().max().item() == 0.0

    loss_ref = sum(t.sum() for t in out_ref if t is not None)
    loss_hooked = sum(t.sum() for t in out_hooked if t is not None)
    loss_ref.backward()
    loss_hooked.backward()

    assert torch.allclose(images_hooked.grad, images_ref.grad, atol=1e-6)
    assert torch.allclose(states_hooked.grad, states_ref.grad, atol=1e-6)
    _assert_grad_parity(built_hooked, ref, atol=1e-6)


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
