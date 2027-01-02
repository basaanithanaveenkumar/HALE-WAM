"""Future-frame prediction with a DiT trained with MeanFlow, and its image losses."""

from Navik_VLA.losses.composite.visual_prediction_loss import F_func_temporal, make_dit_config
from Navik_VLA.nn.models.visual_prediction.mean_flow import MeanFlow
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import (
    RGBFramePredictor,
    VisualDiTPredictor,
)

__all__ = ["F_func_temporal", "MeanFlow", "RGBFramePredictor", "VisualDiTPredictor", "make_dit_config"]
