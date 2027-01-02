"""Unit tests for ``ResolvedConfigBuilder``."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from Navik_VLA.core.pipeline.resolved_config_builder import ResolvedConfigBuilder


EXPECTED_UNIVERSAL_KEYS = {
    "precision",
    "optimizer",
    "schedule",
    "num_epochs",
    "batch_size",
    "grad_accum_steps",
    "lr",
    "finetune_lr",
    "weight_decay",
    "grad_clip_norm",
    "ema_decay",
    "action_loss_weight",
    "seed",
    "output_dir",
    "stage",
    "backend",
    "model_config",
    "data_mix_config",
    "training_config",
    "metrics_config",
    "viz_config",
    "logging_config",
    "robot",
    "sim_task",
    "sim_cameras",
    "model",
    "data",
    "viz",
    "eval",
    "hf_sync",
    "init_from",
    "resume_from",
    "auto_resume",
}


class TestDeepMerge:
    """Tests for ``ResolvedConfigBuilder._deep_merge``."""

    def test_recursive_merge_preserves_nested_keys(self) -> None:
        base = {"a": 1, "nested": {"x": 10, "y": 20}, "keep": True}
        extra = {"nested": {"y": 99, "z": 30}, "b": 2}

        merged = ResolvedConfigBuilder._deep_merge(base, extra)

        assert merged == {
            "a": 1,
            "nested": {"x": 10, "y": 99, "z": 30},
            "keep": True,
            "b": 2,
        }

    def test_does_not_mutate_base_or_extra(self) -> None:
        base = {"nested": {"items": [1, 2], "val": "old"}}
        extra = {"nested": {"val": "new", "added": {"k": "v"}}}
        base_snapshot = copy.deepcopy(base)
        extra_snapshot = copy.deepcopy(extra)

        merged = ResolvedConfigBuilder._deep_merge(base, extra)
        merged["nested"]["items"].append(3)
        merged["nested"]["added"]["k"] = "mutated"

        assert base == base_snapshot
        assert extra == extra_snapshot

    def test_non_mapping_overwrites_mapping_and_empty_inputs(self) -> None:
        assert ResolvedConfigBuilder._deep_merge({}, {}) == {}
        assert ResolvedConfigBuilder._deep_merge({"a": {"b": 1}}, {"a": 42}) == {"a": 42}
        assert ResolvedConfigBuilder._deep_merge({"a": 42}, {"a": {"b": 1}}) == {"a": {"b": 1}}


class TestRelativize:
    """Tests for ``ResolvedConfigBuilder._relativize``."""

    def test_path_inside_cwd_becomes_relative_string(self) -> None:
        inside = Path.cwd() / "configs" / "recipes" / "demo.yaml"

        result = ResolvedConfigBuilder._relativize(inside)

        assert result == "configs/recipes/demo.yaml"
        assert isinstance(result, str)

    def test_string_path_inside_cwd_becomes_relative_string(self) -> None:
        inside_str = str(Path.cwd() / "outputs" / "stage1")

        result = ResolvedConfigBuilder._relativize(inside_str)

        assert result == "outputs/stage1"

    def test_path_outside_cwd_is_unchanged(self) -> None:
        outside = "/nonexistent_outside_root/checkpoints/model.pt"

        result = ResolvedConfigBuilder._relativize(outside)

        assert str(result) == outside

    def test_none_and_empty_string_return_none(self) -> None:
        assert ResolvedConfigBuilder._relativize(None) is None
        assert ResolvedConfigBuilder._relativize("") is None


class TestComposeVlaPayload:
    """Tests for ``ResolvedConfigBuilder.compose_vla_payload``."""

    def test_priority_order_merges_correctly(self) -> None:
        stage_spec = {
            "model_spec": {
                "vla_model": {
                    "hidden_dim": 128,
                    "layers": 4,
                }
            },
            "training_spec": {
                "variant": "custom_variant",
                "device": "cuda:0",
                "vla": {
                    "model": {"hidden_dim": 256},
                    "train": {"lr": 5e-4, "epochs": 1, "batch_size": 8},
                    "viz": {"fps": 5},
                    "logging": {"level": "INFO"},
                    "shared_key": "from_training_vla",
                },
                "model_overrides": {
                    "hidden_dim": 512,
                    "lora_rank": 16,
                },
                "train": {
                    "lr": 2e-4,
                    "grad_accum_steps": 4,
                },
            },
            "data_spec": {
                "vla": {
                    "train": {"batch_size": 16},
                    "data": {"mix": "droid"},
                    "shared_key": "from_data",
                }
            },
        }
        resolved_recipe = {
            "_resolved": {
                "visualization": {
                    "rollout": {
                        "vla_viz": {
                            "fps": 10,
                            "quadrant": True,
                        }
                    }
                },
                "logging_spec": {
                    "vla_logging": {
                        "level": "DEBUG",
                        "tensorboard": True,
                    }
                },
            }
        }
        stage_snapshot = copy.deepcopy(stage_spec)
        recipe_snapshot = copy.deepcopy(resolved_recipe)

        payload = ResolvedConfigBuilder.compose_vla_payload(
            stage_spec,
            resolved_recipe=resolved_recipe,
            recipe_name="my_recipe",
            stage="pretrain",
        )

        # Priority checks across all layers.
        assert payload["shared_key"] == "from_data"
        assert payload["model"] == {"hidden_dim": 512, "layers": 4, "lora_rank": 16}
        assert payload["train"] == {
            "lr": 2e-4,
            "epochs": 1,
            "batch_size": 16,
            "grad_accum_steps": 4,
        }
        assert payload["viz"] == {"fps": 5, "quadrant": True}
        assert payload["logging"] == {"level": "INFO", "tensorboard": True}
        assert payload["data"] == {"mix": "droid"}
        assert payload["variant"] == "custom_variant"
        assert payload["device"] == "cuda:0"
        # Inputs must not be mutated.
        assert stage_spec == stage_snapshot
        assert resolved_recipe == recipe_snapshot

    def test_variant_fallback_from_recipe_and_stage(self) -> None:
        payload = ResolvedConfigBuilder.compose_vla_payload(
            {},
            recipe_name="navik_v1",
            stage="finetune",
        )

        assert payload["variant"] == "navik_v1_finetune"

    def test_variant_fallback_when_empty_inputs(self) -> None:
        payload = ResolvedConfigBuilder.compose_vla_payload({})

        assert payload["variant"] == "hale_wam_run"


class TestBuildUniversalConfig:
    """Tests for ``ResolvedConfigBuilder.build_universal_config``."""

    def test_contains_all_expected_top_level_keys_and_defaults(self, tmp_path: Path) -> None:
        stage_spec = {
            "backend": "vla",
            "training_spec": {
                "precision": "bf16",
                "optimizer": "muon",
                "num_epochs": 10,
                "batch_size": 4,
                "grad_accum_steps": 2,
                "lr": 3e-4,
                "seed": 42,
            },
            "metrics_paths": [str(Path.cwd() / "configs" / "metrics" / "default.yaml")],
        }
        resolved_recipe = {
            "_resolved": {
                "visualization_paths": [
                    str(Path.cwd() / "configs" / "viz" / "a.yaml"),
                    str(Path.cwd() / "configs" / "viz" / "b.yaml"),
                ],
            }
        }
        payload = {
            "model": {"hidden_dim": 256},
            "data": {"hf_stream": {"robot": "aloha_bimanual"}},
            "viz": {"fps": 10},
            "eval": {"interval": 1},
        }

        cfg = ResolvedConfigBuilder.build_universal_config(
            stage="pretrain",
            stage_spec=stage_spec,
            payload=payload,
            sdir=tmp_path / "run_dir",
            resolved_recipe=resolved_recipe,
            init_ckpt=None,
            resume=None,
        )

        assert EXPECTED_UNIVERSAL_KEYS.issubset(cfg.keys())
        assert cfg["stage"] == "pretrain"
        assert cfg["schedule"] == {
            "type": "cosine",
            "warmup_fraction": 0.05,
            "min_lr_ratio": 0.05,
        }
        assert cfg["hf_sync"] == {"enabled": False}
        assert cfg["robot"] == "aloha_bimanual"
        # Single-item metrics_paths unwraps to a string; multi-item stays a list.
        assert cfg["metrics_config"] == "configs/metrics/default.yaml"
        assert cfg["viz_config"] == [
            "configs/viz/a.yaml",
            "configs/viz/b.yaml",
        ]
        assert cfg["init_from"] is None
        assert cfg["resume_from"] is None

    def test_robot_fallbacks_sim_task_and_unknown(self, tmp_path: Path) -> None:
        cfg_sim = ResolvedConfigBuilder.build_universal_config(
            stage="sim_sft",
            stage_spec={},
            payload={"data": {"sim_task": "bimanual_lift"}},
            sdir=tmp_path,
        )
        assert cfg_sim["robot"] == "bimanual_panda"

        cfg_unknown = ResolvedConfigBuilder.build_universal_config(
            stage="empty",
            stage_spec={},
            payload={"data": {}},
            sdir=tmp_path,
        )
        assert cfg_unknown["robot"] == "unknown"

    def test_custom_schedule_hf_sync_and_checkpoints(self, tmp_path: Path) -> None:
        custom_schedule = {"type": "constant", "warmup_fraction": 0.1}
        custom_hf_sync = {"enabled": True, "repo_id": "org/hale-wam"}
        init_ckpt = Path.cwd() / "checkpoints" / "base.pt"
        resume_ckpt = "/external/resume/last.pt"

        cfg = ResolvedConfigBuilder.build_universal_config(
            stage="finetune",
            stage_spec={"training_spec": {"schedule": custom_schedule}},
            payload={},
            sdir=tmp_path,
            resolved_recipe={"hf_sync": custom_hf_sync},
            init_ckpt=init_ckpt,
            resume=resume_ckpt,
        )

        assert cfg["schedule"] == custom_schedule
        assert cfg["hf_sync"] == custom_hf_sync
        assert cfg["init_from"] == "checkpoints/base.pt"
        assert cfg["resume_from"] == resume_ckpt


class TestWriteUniversalConfig:
    """Tests for ``ResolvedConfigBuilder.write_universal_config``."""

    def test_creates_parents_preserves_key_order_and_round_trips(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "dir" / "resolved_config.yaml"
        payload = {
            "zebra": 1,
            "alpha": {"second": "b", "first": "a"},
            "middle": [3, 1, 2],
        }

        returned_path = ResolvedConfigBuilder.write_universal_config(target, payload)

        assert returned_path == target
        assert target.is_file()

        raw_text = target.read_text(encoding="utf-8")
        assert raw_text.index("zebra:") < raw_text.index("alpha:") < raw_text.index("middle:")

        loaded = yaml.safe_load(raw_text)
        assert loaded == payload
