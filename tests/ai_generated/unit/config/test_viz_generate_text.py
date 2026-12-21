"""Unit tests for the ``viz.generate_text`` caption toggle (config -> argparse -> visualizers)."""

from __future__ import annotations

from Halo_VLA.core.config.run_config import VLARunConfig
from Halo_VLA.training.train_arg_parser import parse_args
from Halo_VLA.visualization.epoch_visualizer import EpochVisualizer
from Halo_VLA.visualization.showcase.prediction_collector import PredictionCollector


def test_viz_generate_text_maps_to_vis_generate_text() -> None:
    run = VLARunConfig.model_validate({"viz": {"generate_text": False}})
    assert run.viz.generate_text is False
    assert run.train_arguments()["vis_generate_text"] is False


def test_master_configs_generate_model_text_for_visualizations() -> None:
    for name in ("base", "pretrain", "midtrain"):
        args = parse_args(["--config", f"configs/nimbus/{name}.yaml"])
        assert args.vis_generate_text is True, name


def test_cli_can_disable_visualization_captions() -> None:
    args = parse_args(["--config", "configs/nimbus/pretrain.yaml", "--no-vis_generate_text"])
    assert args.vis_generate_text is False


def test_visualizers_default_captions_on_and_accept_the_toggle() -> None:
    assert EpochVisualizer().generate_text is True
    assert EpochVisualizer(generate_text=False).generate_text is False
    assert PredictionCollector(None, None, "cpu").generate_text is True
    assert PredictionCollector(None, None, "cpu", generate_text=False).generate_text is False
