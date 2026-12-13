"""Targets in the run config, and the refusal to train geometry on data without labels."""

import sys
from pathlib import Path

import pytest

from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.training.train_arg_parser import parse_args
from Halo_VLA.training.train_dataloaders import _check_geometry_labels, _geometry_targets

CONFIGS = Path(__file__).parents[4] / "configs"


def args_for(config: str, *extra: str):
    old = sys.argv
    sys.argv = ["train", "--config", str(CONFIGS / config), *extra]
    try:
        return parse_args()
    finally:
        sys.argv = old


def test_configs_on_unlabelled_data_ask_for_rgb_and_droid_uses_the_default():
    assert args_for("base.yaml").world_model_targets == ["rgb"]
    assert args_for("language_dream.yaml").world_model_targets == ["rgb"]
    droid = args_for("droid_one_episode.yaml")
    assert (
        droid.world_model_targets == ["depth", "normal"] and droid.droid_geometry_teacher == "da3"
    )
    assert args_for("droid_one_episode_geometry.yaml").world_model_targets == [
        "rgb",
        "depth",
        "normal",
    ]


def test_rgb_runs_never_build_labels():
    bc = args_for("aloha_bimanual_bc.yaml")
    assert bc.droid_geometry_cache_dir is not None  # inherited from the DROID config
    assert _geometry_targets(bc) == []  # but an RGB run does not use it


def test_geometry_on_data_without_labels_is_refused():
    with pytest.raises(HaloVLAConfigError, match="world_model.targets"):
        _check_geometry_labels(args_for("base.yaml", "--world_model_targets", "depth", "normal"))
    _check_geometry_labels(args_for("droid_one_episode.yaml"))  # labels configured: fine
