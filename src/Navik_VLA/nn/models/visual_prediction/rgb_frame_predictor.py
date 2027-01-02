"""Future-frame prediction with a Diffusion Transformer trained with MeanFlow."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.models.visual_prediction.mean_flow import MeanFlow
from Navik_VLA.nn.models.visual_prediction.rgb_predictor_conditioning_mixin import (
    RGBPredictorConditioningMixin,
    frame_pos_embedding,
)
from Navik_VLA.nn.models.visual_prediction.rgb_predictor_geometry_mixin import (
    MIN_AUX_SNR_R,
    RGBPredictorGeometryMixin,
)
from Navik_VLA.nn.models.visual_prediction.rgb_predictor_init_mixin import (
    RGB_EDGE_LOSS_WEIGHT,
    RGBPredictorInitMixin,
)
from Navik_VLA.nn.models.visual_prediction.rgb_predictor_loss_mixin import RGBPredictorLossMixin
from Navik_VLA.nn.models.visual_prediction.rgb_predictor_sampling_mixin import (
    RGBPredictorSamplingMixin,
)
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets

_frame_pos_embedding = frame_pos_embedding

__all__ = [
    "MIN_AUX_SNR_R",
    "RGBFramePredictor",
    "RGB_EDGE_LOSS_WEIGHT",
    "VisualDiTPredictor",
    "_frame_pos_embedding",
]


@MODELS.register_module(name="rgb_frame_predictor")
class RGBFramePredictor(
    RGBPredictorInitMixin,
    RGBPredictorConditioningMixin,
    RGBPredictorGeometryMixin,
    RGBPredictorLossMixin,
    RGBPredictorSamplingMixin,
    nn.Module,
):
    """DiT that predicts up to ``num_predict_frames`` future RGB/geometry/flow frames.

    Call :meth:`compute_loss` in training and :meth:`predict_future_frames` at inference.
    """

    input_ports = (
        PortSpec("future_rgb", ("B", "F", "C", "H", "W"), "floating"),
        PortSpec("text_emb", ("...", "D"), "floating"),
    )
    output_ports = (PortSpec("loss_rgb_total", (), "floating"),)

    def __init__(self, config: Any, num_predict_frames: int = 4) -> None:
        """Initialize the DiT predictor, conditioning cross-attention, and loss heads."""
        super().__init__()
        self.config = config
        self.num_predict_frames = num_predict_frames
        self.context_window = max(1, int(getattr(config, "world_model_context_window", 2)))
        self.mean_flow = MeanFlow.from_config(config)
        self.dino_alignment = str(getattr(config, "dit_dino_alignment", "repa"))
        self.decoder_type = str(getattr(config, "dit_decoder_type", "patch_linear"))
        self.uses_dino_latent_dit = self.decoder_type == "dino_latent_decoder"
        self.uses_dino_latent_flow = self.decoder_type == "dino_latent_flow"
        self.num_world_tokens_per_frame = max(1, int(getattr(config, "num_world_tokens_per_frame", 1)))
        self.timestep_shift = float(getattr(config, "dit_timestep_shift", 1.0))
        self.cfg_dropout_prob = float(getattr(config, "dit_cfg_dropout_prob", 0.0))
        self.prior_bridge = bool(getattr(config, "world_model_prior_bridge", True))
        self.prior_std = float(getattr(config, "world_model_prior_std", 1.0))

        context_dim = config.emb_dim
        self.targets = WorldModelTargets(getattr(config, "world_model_targets", ("rgb",)))
        self.rgb_channels = self.targets.rgb_channels
        self.geometry_channels = self.targets.channels - self.rgb_channels
        modality_slices = {
            name: (self.targets.slice(name).start, self.targets.slice(name).stop)
            for name in self.targets.spatial_names
        }

        # Initialize submodules in identical order to preserve RNG state and state_dict keys.
        self._init_dit_backbone(config, modality_slices, context_dim)
        self._init_loss_modules(config)
        self._init_ego_motion_heads(config, context_dim)
        self._init_conditioning_layers(config, num_predict_frames, context_dim)

    @property
    def uses_joint_dino_flow(self) -> bool:
        """True when DINOv2 targets are sampled/trained as a joint noisy input stream."""
        return self.targets.has_dino and self.dino_alignment == "joint_flow"


VisualDiTPredictor = RGBFramePredictor
