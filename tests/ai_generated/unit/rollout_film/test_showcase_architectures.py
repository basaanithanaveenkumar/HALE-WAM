"""Unit tests for multi-architecture showcase diagrams and config-driven episodes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.visualization.showcase.architecture_episode_builder import ArchitectureEpisodeBuilder
from Halo_VLA.visualization.showcase.architecture_film import ArchitectureFilm
from Halo_VLA.visualization.showcase.decoder_info import DecoderInfo
from Halo_VLA.visualization.showcase.episode import Episode
from Halo_VLA.visualization.showcase.frame_state import (
    ACT,
    DECODE,
    IMAGINE,
    OBSERVE,
    WRITE,
    FrameState,
)
from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction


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
        ({"llm_backbone": "lfm3-1.7b", "lifting_type": "tpvformer", "lifting_output_triplanes": True}, "llm"),
        ({"llm_backbone": "lfm3-omni-2b", "lifting_type": "none"}, "omni"),
        (
            {
                "llm_backbone": "lfm3-omni-2b",
                "lifting_type": "bevformer",
                "omni_allow_lifting_before_projector": True,
            },
            "omni",
        ),
        ({"dual_system": "basic"}, "dual_system"),
    ],
)
def test_decoder_info_from_config_identifies_every_architecture(overrides, expected_kind):
    cfg = HaloVLMConfig(**overrides)
    info = DecoderInfo.from_config(cfg)
    assert info.kind == expected_kind
    assert info.banner_subtitle
    assert len(info.vision_card_lines) >= 2


def test_architecture_film_draws_all_phases_across_variants():
    variants = [
        DecoderInfo(kind="single"),
        DecoderInfo(kind="mot", layers=8),
        DecoderInfo(kind="llm", name="lfm3-1.7b", vision_encoder="fastvit_t8", lifting_type="tpvformer", output_triplanes=True, llm_finetune="lora", use_action_tokens=True),
        DecoderInfo(kind="omni", name="lfm3-omni-2b", llm_finetune="lora"),
        DecoderInfo(kind="omni", name="lfm3-omni-2b", lifting_type="bevformer", omni_pre_projector_lift=True, llm_finetune="lora"),
        DecoderInfo(kind="llm", name="lfm3-1.7b", vision_encoder="fastvit_t8", lifting_type="tpvformer", output_triplanes=True, depth_action_consistency=True, world_model_targets=("rgb", "depth", "normal")),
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


def test_config_episode_builder_resolves_yaml_variants(monkeypatch):
    def fake_rollout(self, width: int = 640, height: int = 360):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        states = np.zeros((40, 14), dtype=np.float32)
        actions = np.zeros((40, 14), dtype=np.float32)
        return [frame] * 40, [frame] * 40, states, actions

    monkeypatch.setattr(ArchitectureEpisodeBuilder, "_record_mujoco_episode", fake_rollout)
    for yaml_path, expected_kind in (
        ("configs/master/base.yaml", "llm"),
        ("configs/examples/omni.yaml", "omni"),
        ("configs/examples/omni_lift.yaml", "omni"),
        ("configs/examples/mot.yaml", "mot"),
        ("configs/dual_system/basic.yaml", "dual_system"),
    ):
        if not Path(yaml_path).is_file():
            continue
        episode = ArchitectureEpisodeBuilder.from_yaml(yaml_path, moments=1).build()
        assert episode.decoder.kind == expected_kind
        assert len(episode.moments) == 1
