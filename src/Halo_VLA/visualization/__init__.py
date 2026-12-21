"""Animations of what the model predicts, and the greedy decoding they share with inference."""

from __future__ import annotations

from Halo_VLA.core.registry import VISUALIZERS


def register_visualizers() -> None:
    """Register core HALE-WAM visualizers in ``Halo_VLA.core.registry.VISUALIZERS``."""
    from Halo_VLA.visualization.attention_rollout_video import render_attention_rollout_video
    from Halo_VLA.visualization.encoder_attention_visualizer import EncoderAttentionVisualizer
    from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer
    from Halo_VLA.visualization.tpv_3d_renderer import TPV3DRenderer

    for name, target in (
        ("epoch_visualizer", EpochVisualizer),
        ("encoder_attention_visualizer", EncoderAttentionVisualizer),
        ("tpv_3d_renderer", TPV3DRenderer),
        ("attention_rollout_video", render_attention_rollout_video),
    ):
        if name not in VISUALIZERS:
            VISUALIZERS.add(name, target)


__all__ = ["register_visualizers"]
