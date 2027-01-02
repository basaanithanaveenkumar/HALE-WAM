"""Animations of what the model predicts, and the greedy decoding they share with inference."""

from __future__ import annotations

from Navik_VLA.core.registry import VISUALIZERS


def register_visualizers() -> None:
    """Register core HALE-WAM visualizers in ``Navik_VLA.core.registry.VISUALIZERS``."""
    from Navik_VLA.visualization.attention_rollout_video import AttentionRolloutVideo
    from Navik_VLA.visualization.encoder_attention_visualizer import EncoderAttentionVisualizer
    from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer
    from Navik_VLA.visualization.horizon_error_plot import HorizonErrorPlot
    from Navik_VLA.visualization.loss_share_plot import LossSharePlot
    from Navik_VLA.visualization.nfe_sweep_plot import NfeSweepPlot
    from Navik_VLA.visualization.prediction_error_strip import PredictionErrorStrip
    from Navik_VLA.visualization.tpv_3d_renderer import Tpv3DRenderer

    for name, target in (
        ("epoch_visualizer", EpochVisualizer),
        ("encoder_attention_visualizer", EncoderAttentionVisualizer),
        ("tpv_3d_renderer", Tpv3DRenderer),
        ("attention_rollout_video", AttentionRolloutVideo),
        ("loss_share_plot", LossSharePlot),
        ("horizon_error_plot", HorizonErrorPlot),
        ("prediction_error_strip", PredictionErrorStrip),
        ("nfe_sweep_plot", NfeSweepPlot),
    ):
        if name not in VISUALIZERS:
            VISUALIZERS.add(name, target)


__all__ = ["register_visualizers"]
