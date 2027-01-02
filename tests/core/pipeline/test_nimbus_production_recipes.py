"""Unit tests for GPU production Nimbus recipes, pretrain mix licensing, and inline pipeline DAGs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from Navik_VLA.core.errors import ConfigSchemaError, CycleError
from Navik_VLA.core.pipeline.pipeline_runner import PipelineRunner
from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader
from Navik_VLA.data.licensing.license_policy import LicensePolicy

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPES_DIR = REPO_ROOT / "configs" / "recipes"
PRETRAIN_MIX_PATH = REPO_ROOT / "configs" / "data" / "mixes" / "nimbus_pretrain_mix.yaml"
LICENSE_POLICY_PATH = REPO_ROOT / "configs" / "data" / "license_policy.yaml"
PROTOTYPE_RECIPE_PATH = RECIPES_DIR / "decoder_transformer_prototype.yaml"

EXPECTED_INLINE_PIPELINE_STAGES = {
    "generate",
    "preprocess",
    "pretrain",
    "midtrain",
    "posttrain",
    "evaluate",
    "visualize",
}


def _write_minimal_recipe(
    path: Path,
    pipeline_mapping: dict[str, Any],
    recipe_name: str = "inline_dag_test",
) -> Path:
    """Write a minimal valid recipe YAML with a custom inline ``pipeline:`` mapping."""
    recipe: dict[str, Any] = {
        "recipe_name": recipe_name,
        "logging": "default",
        "seed": 42,
        "pipeline": pipeline_mapping,
        "stages": {
            "pretrain": {
                "model": "decoder_transformer",
                "data": "decoder_synthetic",
                "processing": "identity",
                "losses": ["decoder_mse"],
                "metrics": ["decoder_metrics"],
                "training": "decoder_pretrain",
                "init_from": None,
            }
        },
        "evaluation": {
            "checkpoint": "pretrain",
            "data": "decoder_synthetic",
            "processing": "identity",
            "metrics": ["decoder_metrics"],
        },
        "visualization": ["decoder_viz"],
        "_resolved": {"configs_root": str(RECIPES_DIR.parent.resolve())},
    }
    path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return path


class TestNimbusProductionRecipes:
    """Tests for the 3 GPU production Nimbus recipes."""

    @pytest.mark.parametrize(
        ("recipe_filename", "expected_algorithm"),
        [
            ("nimbus_bimanual_panda.yaml", "ppo"),
            ("nimbus_aloha_gpu.yaml", "ppo"),
            ("nimbus_aloha_grpo_gpu.yaml", "grpo"),
        ],
    )
    def test_production_recipe_loads_with_expected_stage_chain_and_backends(
        self,
        recipe_filename: str,
        expected_algorithm: str,
    ) -> None:
        """Each production Nimbus recipe resolves stages, init_from chain, backends, and RL settings."""
        loader = RecipeLoader()
        resolved = loader.load(RECIPES_DIR / recipe_filename)

        stages = resolved["stages"]
        assert {"pretrain", "midtrain", "posttrain"}.issubset(stages.keys())

        # Verify init_from chaining across the three training stages.
        assert stages["pretrain"]["init_from"] is None
        assert stages["midtrain"]["init_from"] == "pretrain"
        assert stages["posttrain"]["init_from"] == "midtrain"

        # Verify training backends and RL configuration.
        resolved_stages = resolved["_resolved"]["stages"]
        assert resolved_stages["pretrain"]["training_spec"]["backend"] == "lean_trainer"
        assert resolved_stages["midtrain"]["training_spec"]["backend"] == "lean_trainer"
        posttrain_training = resolved_stages["posttrain"]["training_spec"]
        assert posttrain_training["backend"] == "vlm_ppo"
        assert posttrain_training["rl"]["bc_warm_start"] is False
        assert posttrain_training["rl"]["algorithm"] == expected_algorithm

        # Verify evaluation targets the posttrain checkpoint.
        assert resolved["evaluation"]["checkpoint"] == "posttrain"

    @pytest.mark.parametrize(
        ("recipe_filename", "expected_output_root"),
        [
            ("nimbus_aloha_gpu.yaml", "outputs/runs/nimbus_aloha_gpu"),
            ("nimbus_aloha_grpo_gpu.yaml", "outputs/runs/nimbus_aloha_grpo_gpu"),
        ],
    )
    def test_aloha_gpu_recipes_define_output_root_and_inline_pipeline(
        self,
        recipe_filename: str,
        expected_output_root: str,
    ) -> None:
        """ALOHA GPU recipes set output_root and declare all expected inline pipeline stages."""
        loader = RecipeLoader()
        resolved = loader.load(RECIPES_DIR / recipe_filename)

        assert resolved["output_root"] == expected_output_root
        pipeline_stages = resolved["_resolved"]["pipeline_spec"]["pipeline"]
        assert EXPECTED_INLINE_PIPELINE_STAGES.issubset(pipeline_stages.keys())


class TestNimbusPretrainMixLicense:
    """Tests for commercial permissive licensing and weights on nimbus_pretrain_mix.yaml."""

    def test_pretrain_mix_licenses_allowed_and_weights_sum_to_one(self) -> None:
        """All datasets in nimbus_pretrain_mix.yaml pass LicensePolicy and weights sum to 1.0."""
        mix_data = yaml.safe_load(PRETRAIN_MIX_PATH.read_text(encoding="utf-8"))
        policy = LicensePolicy.from_yaml(LICENSE_POLICY_PATH)

        datasets = mix_data["datasets"]
        assert isinstance(datasets, list)
        assert len(datasets) > 0

        total_weight = 0.0
        for entry in datasets:
            assert "license" in entry and entry["license"]
            policy.assert_allowed([entry["license"]], source_name=entry["repo_id"])
            total_weight += float(entry["weight"])

        assert total_weight == pytest.approx(1.0)


class TestInlinePipelineDag:
    """Tests for inline ``pipeline:`` DAG resolution, cycle detection, and schema validation."""

    def test_valid_inline_pipeline_preserves_topological_order(self, tmp_path: Path) -> None:
        """A minimal recipe with an inline pipeline mapping resolves in topological order."""
        recipe_path = _write_minimal_recipe(
            tmp_path / "valid_inline.yaml",
            pipeline_mapping={
                "evaluate": {"enabled": True, "after": ["pretrain"]},
                "pretrain": {"enabled": True, "after": ["preprocess"]},
                "preprocess": {"enabled": True},
            },
        )
        resolved = RecipeLoader().load(recipe_path)
        order = PipelineRunner(resolved).stage_order()

        assert order == ["preprocess", "pretrain", "evaluate"]

    def test_cyclic_inline_pipeline_raises_cycle_error(self, tmp_path: Path) -> None:
        """An inline cyclic pipeline mapping (a <-> b) raises CycleError."""
        recipe_path = _write_minimal_recipe(
            tmp_path / "cyclic_inline.yaml",
            pipeline_mapping={
                "a": {"enabled": True, "after": ["b"]},
                "b": {"enabled": True, "after": ["a"]},
            },
        )
        with pytest.raises(CycleError):
            RecipeLoader().load(recipe_path)

    def test_empty_inline_pipeline_raises_config_schema_error(self, tmp_path: Path) -> None:
        """An empty inline ``pipeline: {}`` mapping raises ConfigSchemaError."""
        recipe_path = _write_minimal_recipe(
            tmp_path / "empty_inline.yaml",
            pipeline_mapping={},
        )
        with pytest.raises(ConfigSchemaError):
            RecipeLoader().load(recipe_path)


class TestPipelineRunnerOutputRootAndFilter:
    """Tests for PipelineRunner output_root resolution and stages_filter execution."""

    def test_runner_uses_resolved_output_root_when_not_overridden(self, tmp_path: Path) -> None:
        """PipelineRunner(resolved) uses resolved['output_root'] when output_root=None."""
        custom_root = tmp_path / "custom_root"
        resolved = RecipeLoader().load(PROTOTYPE_RECIPE_PATH)
        resolved["output_root"] = str(custom_root)

        runner = PipelineRunner(resolved, output_root=None)
        recipe_name = resolved["recipe_name"]

        assert runner.stage_dir("pretrain") == custom_root / recipe_name / "pretrain"

    def test_runner_stages_filter_executes_only_selected_stage(self, tmp_path: Path) -> None:
        """Running with stages_filter=['preprocess'] returns only preprocess and skips pretrain."""
        resolved = RecipeLoader().load(PROTOTYPE_RECIPE_PATH)
        override_root = tmp_path / "override"
        runner = PipelineRunner(resolved, output_root=override_root)

        results = runner.run(stages_filter=["preprocess"])

        assert list(results.keys()) == ["preprocess"]
        assert not runner.stage_dir("pretrain").exists()

    def test_gpu_backend_evaluate_and_visualize_delegate_without_crashing(
        self, tmp_path: Path
    ) -> None:
        """GPU-backend recipes delegate evaluate/visualize instead of running CPU synthetic pass."""
        resolved = RecipeLoader().load(RECIPES_DIR / "nimbus_aloha_gpu.yaml")
        runner = PipelineRunner(resolved, output_root=tmp_path)
        post_dir = runner.stage_dir("posttrain")
        post_dir.mkdir(parents=True, exist_ok=True)
        (post_dir / "checkpoint.pt").write_bytes(b"gpu-ckpt-placeholder")

        results = runner.run(stages_filter=["evaluate", "visualize"])

        assert results["evaluate"]["delegated"] is True
        assert results["evaluate"]["backend"] == "vlm_ppo"
        assert Path(results["evaluate"]["metrics_path"]).exists()
        assert results["visualize"]["delegated"] is True
        assert results["visualize"]["backend"] == "vlm_ppo"
        assert Path(results["visualize"]["viz_manifest"]).exists()
