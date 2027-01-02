"""Targets in the run config, and the refusal to train geometry on data without labels."""

import sys
from pathlib import Path

import pytest

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.training.train_arg_parser import parse_args
from Navik_VLA.training.train_dataloaders import _check_geometry_labels, _geometry_targets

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
    assert args_for("smoke/language_dream.yaml").world_model_targets == ["rgb"]
    droid = args_for("droid/droid_one_episode.yaml")
    assert (
        droid.world_model_targets == ["depth", "normal"] and droid.droid_geometry_teacher == "da3"
    )
    assert args_for("droid/droid_one_episode_geometry.yaml").world_model_targets == [
        "rgb",
        "depth",
        "normal",
    ]


def test_rgb_runs_never_build_labels():
    bc = args_for("robots/aloha_bimanual_bc.yaml")
    assert bc.droid_geometry_cache_dir is not None  # inherited from the DROID config
    assert _geometry_targets(bc) == []  # but an RGB run does not use it


def test_geometry_on_data_without_labels_is_refused():
    with pytest.raises(NavikVLAConfigError, match="world_model.targets"):
        _check_geometry_labels(args_for("base.yaml", "--world_model_targets", "depth", "normal"))
    _check_geometry_labels(args_for("droid/droid_one_episode.yaml"))  # labels configured: fine


def test_master_configs_validate_geometry_and_have_no_language_dream():
    base = args_for("base.yaml")
    master = args_for("nimbus_tpv/base.yaml")
    pre = args_for("nimbus_tpv/pretrain.yaml")
    mid = args_for("nimbus_tpv/midtrain.yaml")

    assert not hasattr(base, "language_dream_enabled")
    assert base.num_predict_frames == 8
    assert base.keep_ckpts == 1
    assert not hasattr(master, "language_dream_enabled")
    assert master.num_predict_frames == 8
    assert master.keep_ckpts == 1
    assert master.dataset == "hf_stream"
    assert master.model_overrides["lifting_type"] == "tpvformer"
    assert master.model_overrides["lifting_output_triplanes"] is True
    assert master.action_decoding == "both"
    assert pre.action_decoding == "both" and pre.dataset == "egocentric" and pre.num_predict_frames == 8
    assert mid.action_decoding == "both" and mid.dataset == "simulation_bc"
    assert mid.world_model_targets == ["rgb", "depth", "normal", "optical_flow"]
    assert mid.consistency_enabled is True
    assert mid.model_overrides["depth_action_consistency_enabled"] is True
    assert mid.model_overrides["ego_motion_enabled"] is True
    assert mid.num_predict_frames == 8
    assert mid.keep_ckpts == 1

    for cfg in (master, pre, mid):
        _check_geometry_labels(cfg)
