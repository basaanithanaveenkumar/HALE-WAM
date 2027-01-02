"""Unit tests for multi-architecture showcase diagrams and config-driven episodes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.visualization.showcase.architecture_episode_builder import ArchitectureEpisodeBuilder
from Navik_VLA.visualization.showcase.architecture_film import ArchitectureFilm
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.frame_state import (
    ACT,
    DECODE,
    IMAGINE,
    OBSERVE,
    WRITE,
    FrameState,
)
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


def _dummy_moment() -> ShowcasePrediction:
    rgb = np.full((64, 96, 3), 120, dtype=np.uint8)
    return ShowcasePrediction(
        instruction="Carry the orange bar to the goal stand.",
        context=[rgb, rgb, rgb],
        future=[rgb, rgb],
        sampling=[[rgb, rgb], [rgb, rgb]],
        state=np.linspace(-0.5, 0.5, 14, dtype=np.float32),
        true_actions=np.zeros((8, 14), dtype=np.float32),
        predicted_actions=np.linspace(-0.3, 0.3, 8 * 14, dtype=np.float32).reshape(8, 14),
        footnote="unit-test walkthrough",
        predicted_answer="Carrying bar cleanly.",
        seconds=1.2,
    )


@pytest.mark.parametrize(
    ("overrides", "expected_kind"),
    [
        ({}, "single"),
        ({"use_mot": True}, "mot"),
        ({"llm_backbone": "slm4all-v1", "lifting_type": "tpvformer", "lifting_output_triplanes": True}, "llm"),
        ({"llm_backbone": "visionpsy2-490m", "vision_encoder": "none", "lifting_type": "none"}, "omni"),
        ({"llm_backbone": "smolvlm2-256m", "vision_encoder": "none", "lifting_type": "none"}, "omni"),
        ({"dual_system": "basic"}, "dual_system"),
    ],
)
def test_decoder_info_from_config_identifies_every_architecture(overrides, expected_kind):
    cfg = NavikVLMConfig(**overrides)
    info = DecoderInfo.from_config(cfg)
    assert info.kind == expected_kind
    assert info.banner_subtitle
    assert len(info.vision_card_lines) >= 2


def test_architecture_film_draws_all_phases_across_variants():
    variants = [
        DecoderInfo(kind="single"),
        DecoderInfo(kind="mot", layers=8),
        DecoderInfo(kind="llm", name="slm4all-v1", vision_encoder="fastvit_t8", lifting_type="tpvformer", output_triplanes=True, llm_finetune="lora", use_action_tokens=True),
        DecoderInfo(kind="omni", name="visionpsy2-490m", llm_finetune="lora"),
        DecoderInfo(kind="omni", name="smolvlm2-256m", llm_finetune="lora"),
        DecoderInfo(kind="llm", name="slm4all-v1", vision_encoder="fastvit_t8", lifting_type="tpvformer", output_triplanes=True, depth_action_consistency=True, world_model_targets=("rgb", "depth", "normal")),
        DecoderInfo(kind="dual_system", dual_system_preset="basic", dual_system_policy="flow_matching", dual_system_async_steps=4),
    ]
    moment = _dummy_moment()
    for info in variants:
        film = ArchitectureFilm(Episode([moment], decoder=info, duration=4.0, history_seconds=0.4, future_seconds=0.8))
        for phase in (OBSERVE, DECODE, WRITE, IMAGINE, ACT):
            img = film.draw(
                moment,
                FrameState(phase=phase, observed=1, inputs=0.8, decoded=0.5, words=2, queries=0.5, picture=moment.future[0], horizon=0.5, revealed=4, flow=0.3),
            )
            assert isinstance(img, Image.Image)
            assert img.size == ArchitectureFilm.SIZE
