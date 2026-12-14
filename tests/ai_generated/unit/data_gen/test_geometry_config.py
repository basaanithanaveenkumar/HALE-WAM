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


def test_master_configs_keep_language_dream_disabled_and_validate_geometry():
    base = args_for("base.yaml")
    master = args_for("master/base.yaml")
    pre = args_for("master/pretrain.yaml")
    mid = args_for("master/midtrain.yaml")
    ft = args_for("master/finetune.yaml")

    assert base.language_dream_enabled is False
    assert base.consistency_enabled is True
    assert master.language_dream_enabled is False
    assert master.consistency_enabled is True
    assert master.model_overrides["depth_action_consistency_enabled"] is True
    assert master.dataset == "hf_stream"
    assert master.model_overrides["lifting_type"] == "tpvformer"
    assert master.model_overrides["lifting_output_triplanes"] is True
    assert master.action_decoding == "both"
    assert pre.action_decoding == "flow" and pre.dataset == "egocentric"
    assert mid.action_decoding == "both" and mid.dataset == "simulation_bc"
    assert ft.action_decoding == "both" and ft.hf_stage == "finetune"

    for cfg in (master, pre, mid, ft):
        _check_geometry_labels(cfg)
