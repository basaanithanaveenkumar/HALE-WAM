"""Single-operation neural network layers, registered in ``Halo_VLA.core.registry.LAYERS``."""

from Halo_VLA.core.registry import LAYERS
from Halo_VLA.nn.layers.attention.head_attention import HeadAttn
from Halo_VLA.nn.layers.attention.multi_head_attention import MultiHeadAttn
from Halo_VLA.nn.layers.embeddings.ego_motion_embedder import EgoMotionEmbedder
from Halo_VLA.nn.layers.embeddings.patch_embedding import PatchEmb
from Halo_VLA.nn.layers.injection.concat_projection import ConcatProjection
from Halo_VLA.nn.layers.injection.gated_interpolation import GatedInterpolation
from Halo_VLA.nn.layers.injection.normalized_add import NormalizedAdd
from Halo_VLA.nn.layers.lora_linear import LoRALinear
from Halo_VLA.nn.layers.moe_router import MoeRouter
from Halo_VLA.nn.layers.normalization.l2_norm_layer import L2NormLayer
from Halo_VLA.nn.layers.normalization.layer_norm_layer import LayerNormLayer
from Halo_VLA.nn.layers.positional.learned_positional_encoding import LearnedPositionalEncoding
from Halo_VLA.nn.layers.positional.rotary_positional_encoding import RotaryPositionalEncoding
from Halo_VLA.nn.layers.positional.scalar_timestep_embedder import ScalarTimestepEmbedder
from Halo_VLA.nn.layers.positional.sinusoidal_time_embedding import SinusoidalTimeEmbedding
from Halo_VLA.nn.layers.projections.dino_pca_projector import DinoPcaProjector
from Halo_VLA.nn.layers.swiglu_expert import SwigluExpert
from Halo_VLA.nn.layers.upsampling.dy_sample import DySample
from Halo_VLA.nn.layers.vita.qk_norm_attention import QKNormAttention
from Halo_VLA.nn.layers.vita.rms_norm import RMSNorm

for _name, _cls in (
    ("multi_head_attention", MultiHeadAttn),
    ("head_attention", HeadAttn),
    ("patch_embedding", PatchEmb),
    ("ego_motion_embedder", EgoMotionEmbedder),
    ("lora_linear", LoRALinear),
    ("moe_router", MoeRouter),
    ("swiglu_expert", SwigluExpert),
    ("dino_pca_projector", DinoPcaProjector),
    ("dy_sample", DySample),
    ("rms_norm", RMSNorm),
    ("qk_norm_attention", QKNormAttention),
    ("rotary_positional_encoding", RotaryPositionalEncoding),
    ("learned_positional_encoding", LearnedPositionalEncoding),
    ("sinusoidal_time_embedding", SinusoidalTimeEmbedding),
    ("scalar_timestep_embedder", ScalarTimestepEmbedder),
    ("layer_norm", LayerNormLayer),
    ("l2_norm", L2NormLayer),
    ("concat_projection", ConcatProjection),
    ("normalized_add", NormalizedAdd),
    ("gated_interpolation", GatedInterpolation),
):
    if _name not in LAYERS:
        LAYERS.add(_name, _cls)

__all__ = [
    "ConcatProjection",
    "EgoMotionEmbedder",
    "DySample",
    "DinoPcaProjector",
    "GatedInterpolation",
    "L2NormLayer",
    "LayerNormLayer",
    "MoeRouter",
    "NormalizedAdd",
    "SwigluExpert",
    "HeadAttn",
    "LearnedPositionalEncoding",
    "LoRALinear",
    "MultiHeadAttn",
    "PatchEmb",
    "QKNormAttention",
    "RMSNorm",
    "RotaryPositionalEncoding",
    "ScalarTimestepEmbedder",
    "SinusoidalTimeEmbedding",
]
