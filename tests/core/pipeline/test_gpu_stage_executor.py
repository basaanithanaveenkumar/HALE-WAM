"""Unit tests for GpuStageExecutor."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

from Navik_VLA.core.pipeline.gpu_stage_executor import GpuStageExecutor


def test_supported_backends_constant() -> None:
    """Verify SUPPORTED_BACKENDS matches the approved spec."""
    assert GpuStageExecutor.SUPPORTED_BACKENDS == frozenset({"lean_trainer", "vlm_ppo"})


def test_deep_merge_recursive_and_non_mutating() -> None:
    """Verify _deep_merge recursively merges nested dicts without mutating inputs."""
    base: dict[str, Any] = {
        "a": 1,
        "nested": {"x": 10, "y": 20, "deep": {"k1": "v1"}},
        "keep": True,
    }
    extra: dict[str, Any] = {
        "a": 2,
        "nested": {"y": 99, "z": 30, "deep": {"k2": "v2"}},
        "added": "ok",
    }

    merged = GpuStageExecutor._deep_merge(base, extra)

    assert merged == {
        "a": 2,
        "nested": {"x": 10, "y": 99, "z": 30, "deep": {"k1": "v1", "k2": "v2"}},
        "keep": True,
        "added": "ok",
    }
    # Inputs must remain unmutated.
    assert base == {
        "a": 1,
        "nested": {"x": 10, "y": 20, "deep": {"k1": "v1"}},
        "keep": True,
    }
    assert extra == {
        "a": 2,
        "nested": {"y": 99, "z": 30, "deep": {"k2": "v2"}},
        "added": "ok",
    }


def test_publish_checkpoint_creates_and_overwrites(tmp_path: Path) -> None:
    """Verify _publish_checkpoint links/copies src to dst and overwrites existing targets."""
    src_a = tmp_path / "model_a.pt"
    src_b = tmp_path / "model_b.pt"
    dst = tmp_path / "checkpoint.pt"
    src_a.write_bytes(b"weights-a")
    src_b.write_bytes(b"weights-b")

    result = GpuStageExecutor._publish_checkpoint(src_a, dst)
    assert result == dst
    assert dst.exists()
    assert dst.read_bytes() == b"weights-a"

    # Overwrite existing symlink or file at dst.
    result_b = GpuStageExecutor._publish_checkpoint(src_b, dst)
    assert result_b == dst
    assert dst.exists()
    assert dst.read_bytes() == b"weights-b"

    # Overwrite a regular file at dst.
    dst.unlink()
    dst.write_bytes(b"stale-regular-file")
    GpuStageExecutor._publish_checkpoint(src_a, dst)
    assert dst.read_bytes() == b"weights-a"


@pytest.mark.parametrize(
    "stage_spec",
    [
        {},
        {"training_spec": {}},
        {"training_spec": {"backend": "unknown_backend"}},
    ],
)
def test_run_raises_value_error_for_missing_or_unknown_backend(
    tmp_path: Path,
    stage_spec: dict[str, Any],
) -> None:
    """Verify run raises ValueError when backend is missing or unsupported."""
    executor = GpuStageExecutor()
    with pytest.raises(ValueError):
        executor.run(
            stage="stage1",
            stage_spec=stage_spec,
            sdir=tmp_path / "stage1",
            recipe_name="test_recipe",
            stage_dir_fn=lambda name: tmp_path / name,
            init_ckpt=None,
        )


def test_run_lean_trainer_writes_config_and_publishes_best(tmp_path: Path) -> None:
    """Verify lean_trainer backend merges configs, sets paths, runs trainer, publishes best."""
    executor = GpuStageExecutor()
    sdir = tmp_path / "pretrain"
    sdir.mkdir(parents=True)
    init_ckpt = tmp_path / "init.pt"
    init_ckpt.write_bytes(b"init-weights")

    stage_spec = {
        "training_spec": {
            "backend": "lean_trainer",
            "vla": {
                "model": {"dim": 64},
                "train": {"epochs": 2},
            },
        },
        "data_spec": {
            "vla": {
                "train": {"lr": 1e-4},
                "data": {"batch_size": 4},
            },
        },
    }

    parsed_sentinel = MagicMock(name="parsed_args")

    def fake_train_lean(args: Any) -> None:
        cfg_path = sdir / "vla_run.yaml"
        loaded = yaml.safe_load(cfg_path.read_text())
        ckpt_dir = Path(loaded["train"]["checkpoint"]["dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "navik_vla_best.pt").write_bytes(b"best-ckpt")
        (ckpt_dir / "navik_vla_final.pt").write_bytes(b"final-ckpt")

    with (
        patch("Navik_VLA.training.train_arg_parser.parse_args", return_value=parsed_sentinel) as mock_parse,
        patch("Navik_VLA.training.lean_trainer.train_lean", side_effect=fake_train_lean) as mock_train,
    ):
        result = executor.run(
            stage="pretrain",
            stage_spec=stage_spec,
            sdir=sdir,
            recipe_name="demo_recipe",
            stage_dir_fn=lambda name: tmp_path / name,
            init_ckpt=init_ckpt,
            resume="auto",
        )

    assert isinstance(result, dict)
    mock_parse.assert_called_once()
    mock_train.assert_called_once_with(parsed_sentinel)

    vla_yaml = sdir / "vla_run.yaml"
    assert vla_yaml.exists()
    cfg = yaml.safe_load(vla_yaml.read_text())
    assert cfg["model"]["dim"] == 64
    assert cfg["train"]["epochs"] == 2
    assert cfg["train"]["lr"] == 1e-4
    assert cfg["data"]["batch_size"] == 4
    assert "dir" in cfg["train"]["checkpoint"]
    assert cfg["train"]["init_from"] == str(init_ckpt)
    assert cfg["train"]["resume"] == "auto"
    assert "tensorboard_dir" in cfg["logging"]

    published = sdir / "checkpoint.pt"
    assert published.exists()
    assert published.read_bytes() == b"best-ckpt"


def test_run_lean_trainer_falls_back_to_final_checkpoint(tmp_path: Path) -> None:
    """Verify lean_trainer falls back to navik_vla_final.pt when best is absent."""
    executor = GpuStageExecutor()
    sdir = tmp_path / "finetune"
    sdir.mkdir(parents=True)

    stage_spec = {
        "training_spec": {
            "backend": "lean_trainer",
            "vla": {"train": {"epochs": 1}},
        },
    }

    def fake_train_lean(_args: Any) -> None:
        cfg = yaml.safe_load((sdir / "vla_run.yaml").read_text())
        ckpt_dir = Path(cfg["train"]["checkpoint"]["dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "navik_vla_final.pt").write_bytes(b"final-only-ckpt")

    with (
        patch("Navik_VLA.training.train_arg_parser.parse_args", return_value=MagicMock()),
        patch("Navik_VLA.training.lean_trainer.train_lean", side_effect=fake_train_lean),
    ):
        executor.run(
            stage="finetune",
            stage_spec=stage_spec,
            sdir=sdir,
            recipe_name="demo_recipe",
            stage_dir_fn=lambda name: tmp_path / name,
            init_ckpt=None,
        )

    published = sdir / "checkpoint.pt"
    assert published.exists()
    assert published.read_bytes() == b"final-only-ckpt"


def test_run_vlm_ppo_resolves_vla_config_and_publishes_checkpoint(tmp_path: Path) -> None:
    """Verify vlm_ppo backend resolves trunk.vla_config, runs vlm_ppo, and publishes <algo>.pt."""
    executor = GpuStageExecutor()
    pretrain_dir = tmp_path / "pretrain"
    pretrain_dir.mkdir(parents=True)
    pretrain_yaml = pretrain_dir / "vla_run.yaml"
    pretrain_yaml.write_text("model: {}\n")

    sdir = tmp_path / "rl_stage"
    sdir.mkdir(parents=True)
    init_ckpt = pretrain_dir / "checkpoint.pt"
    init_ckpt.write_bytes(b"pretrained-weights")

    stage_spec = {
        "training_spec": {
            "backend": "vlm_ppo",
            "rl": {
                "algorithm": "ppo",
                "trunk": {"vla_config": "pretrain"},
            },
        },
    }

    loaded_cfg_sentinel = MagicMock(name="loaded_vlm_ppo_cfg")

    def fake_vlm_ppo_run(mode: str, _cfg: Any) -> None:
        assert mode == "all"
        written = yaml.safe_load((sdir / "vlm_ppo_run.yaml").read_text())
        out_dir = Path(written["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ppo.pt").write_bytes(b"ppo-rl-weights")

    with (
        patch("hale_core.config.load_registered_config", return_value=loaded_cfg_sentinel) as mock_load,
        patch("Navik_VLA.cli.vlm_ppo.run", side_effect=fake_vlm_ppo_run) as mock_ppo_run,
    ):
        result = executor.run(
            stage="rl_stage",
            stage_spec=stage_spec,
            sdir=sdir,
            recipe_name="demo_recipe",
            stage_dir_fn=lambda name: tmp_path / name,
            init_ckpt=init_ckpt,
        )

    assert isinstance(result, dict)
    mock_load.assert_called_once()
    mock_ppo_run.assert_called_once_with("all", loaded_cfg_sentinel)

    ppo_yaml = sdir / "vlm_ppo_run.yaml"
    assert ppo_yaml.exists()
    written = yaml.safe_load(ppo_yaml.read_text())
    assert written["trunk"]["vla_config"] == str(pretrain_yaml)
    assert "output_dir" in written
    assert written["init_from"] == str(init_ckpt)
    assert "checkpoint" in written["ppo"]

    published = sdir / "checkpoint.pt"
    assert published.exists()
    assert published.read_bytes() == b"ppo-rl-weights"
