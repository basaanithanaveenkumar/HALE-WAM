"""Old-code behaviour and checkpoint-key tests for remaining Section 9 models."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.ports.port_validator import PortValidator
from Navik_VLA.nn.models.backbones.dit import DiT
from Navik_VLA.nn.models.backbones.vision_transformer import VisTransformer
from Navik_VLA.nn.models.navik_vla.navik_vlm import NavikVLM
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor


def _tiny_vlm_config() -> NavikVLMConfig:
    """Return a tiny CPU-only NavikVLMConfig with zero HuggingFace downloads."""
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


class TestVisTransformerBehaviour:
    """Behaviour and checkpoint-key checks for VisTransformer."""

    def test_forward_shape_determinism_and_gradients(self) -> None:
        torch.manual_seed(0)
        model = VisTransformer(
            img_size=32,
            p_size=8,
            in_chans=3,
            emb_dim=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            drop_fact=0.0,
        )
        x = torch.randn(2, 3, 32, 32, requires_grad=True)

        model.eval()
        out1 = model(x)
        out2 = model(x)

        assert out1.shape == (2, 16, 32)
        assert torch.isfinite(out1).all()
        assert torch.equal(out1, out2)

        model.train()
        out = model(x)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for param in model.parameters():
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()

    def test_state_dict_keys_preserved(self) -> None:
        model = VisTransformer(
            img_size=32,
            p_size=8,
            in_chans=3,
            emb_dim=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            drop_fact=0.0,
        )
        keys = set(model.state_dict().keys())

        assert len(keys) == 49
        assert "pos_embed" in keys
        assert any(k.startswith("patch_emb.") for k in keys)
        assert any(k.startswith("lay_norm.") for k in keys)
        assert any(k.startswith("transformer.0.") for k in keys)
        assert any(k.startswith("transformer.1.") for k in keys)

    def test_port_validator_hooks_non_interference(self) -> None:
        torch.manual_seed(1)
        model = VisTransformer(
            img_size=32,
            p_size=8,
            in_chans=3,
            emb_dim=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            drop_fact=0.0,
        )
        model.eval()
        x = torch.randn(2, 3, 32, 32)
        keys_before = list(model.state_dict().keys())
        out_before = model(x)

        handles = PortValidator.attach_hooks(
            model,
            input_ports=(PortSpec("x", ("B", "C", "H", "W"), "floating"),),
            output_ports=(PortSpec("tokens", ("B", "P", "D"), "floating"),),
            node_path="vis_transformer",
        )
        try:
            assert list(model.state_dict().keys()) == keys_before
            out_after = model(x)
            assert torch.equal(out_before, out_after)
        finally:
            for handle in handles:
                handle.remove()


class TestDiTBehaviour:
    """Behaviour and checkpoint-key checks for DiT."""

    def test_forward_shape_determinism_and_gradients(self) -> None:
        torch.manual_seed(2)
        model = DiT(_tiny_vlm_config())
        x = torch.randn(2, 3, 16, 16, requires_grad=True)
        t = torch.tensor([0.25, 0.75], dtype=torch.float32)
        context = torch.randn(2, 32)

        model.eval()
        out1 = model(x, t, context=context)
        out2 = model(x, t, context=context)

        assert isinstance(out1, torch.Tensor)
        assert out1.shape == (2, 3, 16, 16)
        assert torch.isfinite(out1).all()
        assert torch.equal(out1, out2)

        model.train()
        out = model(x, t, context=context)
        assert isinstance(out, torch.Tensor)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

    def test_state_dict_keys_preserved(self) -> None:
        model = DiT(_tiny_vlm_config())
        keys = set(model.state_dict().keys())

        assert len(keys) == 37
        assert "pos_embed" in keys
        assert any(k.startswith("patch_embed.") for k in keys)
        assert any(k.startswith("blocks.0.") for k in keys)
        assert any(k.startswith("blocks.1.") for k in keys)
        assert any(k.startswith("unpatch_embed.") for k in keys)

    def test_port_validator_hooks_non_interference(self) -> None:
        torch.manual_seed(3)
        model = DiT(_tiny_vlm_config())
        model.eval()
        x = torch.randn(2, 3, 16, 16)
        t = torch.tensor([0.1, 0.9], dtype=torch.float32)
        context = torch.randn(2, 32)
        keys_before = list(model.state_dict().keys())
        out_before = model(x, t, context=context)

        handles = PortValidator.attach_hooks(
            model,
            input_ports=(
                PortSpec("x", ("B", "C", "H", "W"), "floating"),
                PortSpec("t", ("B",), "floating"),
            ),
            output_ports=(PortSpec("velocity", ("B", "C", "H", "W"), "floating"),),
            node_path="dit",
        )
        try:
            assert list(model.state_dict().keys()) == keys_before
            out_after = model(x, t, context=context)
            assert isinstance(out_before, torch.Tensor)
            assert isinstance(out_after, torch.Tensor)
            assert torch.equal(out_before, out_after)
        finally:
            for handle in handles:
                handle.remove()


class TestRGBFramePredictorBehaviour:
    """Behaviour and checkpoint-key checks for RGBFramePredictor."""

    def test_predict_and_compute_loss(self) -> None:
        torch.manual_seed(4)
        model = RGBFramePredictor(_tiny_vlm_config(), num_predict_frames=2)
        text_emb = torch.randn(2, 32)
        wv_q = torch.randn(2, 2, 32)
        future_rgb = torch.randn(2, 2, 3, 16, 16)

        model.eval()
        pred = model.predict_future_frames(
            16,
            16,
            text_emb,
            num_frames=2,
            num_steps=2,
            world_video_query_hiddens=wv_q,
        )
        assert pred.shape == (2, 2, 3, 16, 16)
        assert torch.isfinite(pred).all()

        model.train()
        losses = model.compute_loss(
            future_rgb,
            text_emb,
            num_frames=2,
            world_video_query_hiddens=wv_q,
        )
        assert isinstance(losses, dict)
        assert "loss_rgb_total" in losses
        total_loss = losses["loss_rgb_total"]
        assert torch.isfinite(total_loss).all()
        total_loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

    def test_state_dict_keys_preserved(self) -> None:
        model = RGBFramePredictor(_tiny_vlm_config(), num_predict_frames=2)
        keys = set(model.state_dict().keys())
        assert len(keys) == 57


class TestNavikVLMBehaviour:
    """Behaviour and checkpoint-key checks for NavikVLM."""

    def test_forward_outputs_and_gradients(self) -> None:
        torch.manual_seed(5)
        model = NavikVLM(_tiny_vlm_config())
        images = torch.randn(2, 1, 3, 32, 32)
        input_ids = torch.tensor(
            [
                [1, 10, 12, 11, 13, 2, 3],
                [1, 10, 12, 11, 13, 4, 5],
            ],
            dtype=torch.long,
        )
        attn_mask = torch.ones(2, 7, dtype=torch.long)
        states = torch.randn(2, 1, 4)

        logits, action_hiddens, visual_context_emb, world_video_query_hiddens = model(
            images,
            input_ids,
            attn_mask,
            states,
        )

        assert logits is not None and torch.isfinite(logits).all()
        assert action_hiddens is not None and torch.isfinite(action_hiddens).all()
        assert visual_context_emb is not None and torch.isfinite(visual_context_emb).all()
        assert (
            world_video_query_hiddens is not None
            and torch.isfinite(world_video_query_hiddens).all()
        )

        loss = (
            logits.sum()
            + action_hiddens.sum()
            + visual_context_emb.sum()
            + world_video_query_hiddens.sum()
        )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

    def test_state_dict_keys_preserved(self) -> None:
        model = NavikVLM(_tiny_vlm_config())
        keys = set(model.state_dict().keys())
        assert len(keys) == 207
