"""Builds one stub component and its dummy input for ``scripts/profile_model.py``."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from hale_core.registry import NamedRegistry

from Navik_VLA.metrics.performance.stubs import (
    StubActionDecoder,
    StubDecoderTransformer,
    StubNavikVLA,
    StubViT,
)

#: ``--component`` name -> builder; add a component by registering a function here.
PROFILE_COMPONENTS = NamedRegistry("profile component")

#: input resolution of the stub ViT (matches the real 224-px Navik-VLA encoder)
IMAGE_SIZE = 224
#: 14x14 ViT patches plus a short text/action tail, the decoder's typical sequence length
DECODER_SEQ_LEN = 196 + 8


@dataclass(frozen=True)
class ProfileComponentBuilder:
    """Model width settings shared by every profiled component.

    Attributes:
        batch_size: dummy batch size.
        emb_dim: model width (1024 for full scale).
        n_layers: transformer depth (6 for full scale).
        n_heads: attention heads (8 for full scale).
        mlp_dim: MLP hidden width (2048 for full scale).
    """

    batch_size: int
    emb_dim: int
    n_layers: int
    n_heads: int
    mlp_dim: int

    def build(self, component: str) -> tuple[nn.Module, torch.Tensor | tuple[torch.Tensor, ...]]:
        """Return ``(model, dummy_input)`` for the registered ``component``.

        Raises:
            hale_core.exceptions.RegistryError: for an unknown component name.
        """
        return PROFILE_COMPONENTS.get(component)(self)


@PROFILE_COMPONENTS.register_module(name="vit")
def _build_vit(b: ProfileComponentBuilder):
    model = StubViT(emb_dim=b.emb_dim, n_layers=b.n_layers, n_heads=b.n_heads, mlp_dim=b.mlp_dim)
    return model, torch.randn(b.batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)


@PROFILE_COMPONENTS.register_module(name="action")
def _build_action(b: ProfileComponentBuilder):
    return StubActionDecoder(emb_dim=b.emb_dim), torch.randn(b.batch_size, b.emb_dim)


@PROFILE_COMPONENTS.register_module(name="decoder")
def _build_decoder(b: ProfileComponentBuilder):
    model = StubDecoderTransformer(
        emb_dim=b.emb_dim, n_layers=b.n_layers, n_heads=b.n_heads, mlp_dim=b.mlp_dim
    )
    return model, torch.randn(b.batch_size, DECODER_SEQ_LEN, b.emb_dim)


@PROFILE_COMPONENTS.register_module(name="vla")
def _build_vla(b: ProfileComponentBuilder):
    model = StubNavikVLA(
        emb_dim=b.emb_dim, n_vit_layers=b.n_layers, n_dec_layers=b.n_layers,
        n_heads=b.n_heads, mlp_dim=b.mlp_dim,
    )
    images = torch.randn(b.batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)
    return model, (images, torch.randn(b.batch_size, b.emb_dim))


@PROFILE_COMPONENTS.register_module(name="vla_inference")
def _build_vla_inference(b: ProfileComponentBuilder):
    """Profile small real NavikVLM inference path without training losses or consistency."""
    from Navik_VLA.core.config import NavikVLMConfig
    from Navik_VLA.metrics.performance.inference_vla_wrapper import InferenceNavikVLMWrapper
    from Navik_VLA.nn.models.navik_vla import NavikVLM

    cfg = NavikVLMConfig(
        emb_dim=b.emb_dim,
        img_size=IMAGE_SIZE,
        patch_size=16,
        vit_num_layers=b.n_layers,
        vit_num_heads=b.n_heads,
        vit_mlp_dim=b.mlp_dim,
        dec_num_layers=b.n_layers,
        dec_num_heads=b.n_heads,
        dec_mlp_dim=b.mlp_dim,
        use_moe=False,
        enable_visual_dit=False,
        action_dim=14,
        state_dim=14,
        action_chunk_size=16,
        depth_action_consistency_enabled=False,
        gradient_checkpointing=False,
    )
    model = NavikVLM(cfg).eval()
    wrapper = InferenceNavikVLMWrapper(model, include_world_model=False)
    ids = torch.tensor(
        [[cfg.image_token_id, cfg.state_token_id, cfg.action_token_id]] * b.batch_size
    )
    dummy = (
        torch.randn(b.batch_size, 1, 3, IMAGE_SIZE, IMAGE_SIZE),
        ids,
        torch.ones_like(ids),
        torch.randn(b.batch_size, 1, cfg.state_dim),
    )
    return wrapper, dummy
