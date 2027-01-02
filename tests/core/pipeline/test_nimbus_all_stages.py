"""End-to-end and config validation tests for all Nimbus Section 9.3/9.5 stages."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.core.pipeline.pipeline_runner import PipelineRunner
from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "configs" / "models"
RECIPES_DIR = REPO_ROOT / "configs" / "recipes"
TRAINING_DIR = REPO_ROOT / "configs" / "training"

NIMBUS_MODEL_CONFIGS: tuple[str, ...] = (
    "nimbus.yaml",
    "nimbus_qwen35_0_8b.yaml",
    "nimbus_smolvlm2_256m.yaml",
    "nimbus_tpv.yaml",
)

NIMBUS_RECIPES: tuple[str, ...] = (
    "nimbus.yaml",
    "nimbus_qwen35_0_8b.yaml",
    "nimbus_smolvlm2_256m.yaml",
    "nimbus_tpv.yaml",
    "nimbus_grpo.yaml",
)

VARIANT_RECIPE_MODELS: tuple[tuple[str, str], ...] = (
    ("nimbus_qwen35_0_8b.yaml", "nimbus_qwen35_0_8b"),
    ("nimbus_smolvlm2_256m.yaml", "nimbus_smolvlm2_256m"),
    ("nimbus_tpv.yaml", "nimbus_tpv"),
)

EXPECTED_STAGE_ORDER: list[str] = [
    "preprocess",
    "pretrain",
    "midtrain",
    "posttrain",
    "evaluate",
    "visualize",
]

TRAIN_STAGES: tuple[str, ...] = ("pretrain", "midtrain", "posttrain")


def _load_training_config(training_entry: str | dict[str, Any]) -> dict[str, Any]:
    """Return a training config mapping from either an inline dict or a config name."""
    if isinstance(training_entry, dict):
        return training_entry
    path = TRAINING_DIR / f"{training_entry}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _extract_model_name(model_entry: str | dict[str, Any]) -> str:
    """Normalize a stage model reference to its YAML stem name."""
    if isinstance(model_entry, dict):
        name = model_entry.get("name", "")
        return Path(str(name)).stem
    return Path(model_entry).stem


def _assert_finite_metrics(metrics_path: Path) -> None:
    """Verify that metrics.json exists and contains at least one finite numeric metric."""
    assert metrics_path.is_file(), f"Missing metrics file: {metrics_path}"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    numeric_values = [
        value
        for value in payload.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    assert len(numeric_values) >= 1, f"Expected numeric metrics in {metrics_path}"
    for value in numeric_values:
        assert math.isfinite(float(value)), f"Non-finite metric in {metrics_path}: {value}"


@pytest.mark.parametrize("model_filename", NIMBUS_MODEL_CONFIGS)
def test_nimbus_model_configs_load_and_validate(model_filename: str) -> None:
    """All 4 Nimbus Section 9.3 model configs load and validate cleanly."""
    model_path = MODELS_DIR / model_filename
    assert model_path.is_file(), f"Missing model config: {model_path}"

    builder = NodeGraphBuilder()
    spec = builder.load_and_validate(model_path)

    assert isinstance(spec, dict)
    assert len(spec) > 0


@pytest.mark.parametrize("recipe_filename", NIMBUS_RECIPES)
def test_nimbus_recipes_load_and_chain_stages(recipe_filename: str) -> None:
    """All 5 Nimbus Section 9.5 recipes resolve stages, init_from chain, and eval checkpoint."""
    recipe_path = RECIPES_DIR / recipe_filename
    assert recipe_path.is_file(), f"Missing recipe config: {recipe_path}"

    resolved = RecipeLoader().load(recipe_path)
    assert isinstance(resolved, dict)
    assert "base" not in resolved
    assert "overrides" not in resolved

    stages = resolved["stages"]
    for stage_name in TRAIN_STAGES:
        assert stage_name in stages

    assert stages["pretrain"].get("init_from") is None
    assert stages["midtrain"].get("init_from") == "pretrain"
    assert stages["posttrain"].get("init_from") == "midtrain"
    assert resolved["evaluation"]["checkpoint"] == "posttrain"


@pytest.mark.parametrize(
    ("recipe_filename", "expected_algorithm"),
    [
        ("nimbus.yaml", "ppo"),
        ("nimbus_grpo.yaml", "grpo"),
    ],
)
def test_nimbus_posttrain_algorithm_and_bc_warm_start(
    recipe_filename: str,
    expected_algorithm: str,
) -> None:
    """Posttrain config uses PPO for nimbus.yaml, GRPO for nimbus_grpo.yaml, and bc_warm_start=False."""
    resolved = RecipeLoader().load(RECIPES_DIR / recipe_filename)
    posttrain_training = _load_training_config(resolved["stages"]["posttrain"]["training"])

    assert posttrain_training["algorithm"] == expected_algorithm
    assert posttrain_training["bc_warm_start"] is False


@pytest.mark.parametrize(("recipe_filename", "expected_model"), VARIANT_RECIPE_MODELS)
def test_nimbus_variant_recipes_bind_matching_model_across_stages(
    recipe_filename: str,
    expected_model: str,
) -> None:
    """Variant recipes bind all 3 training stages to their matching model YAML name."""
    resolved = RecipeLoader().load(RECIPES_DIR / recipe_filename)
    stages = resolved["stages"]

    for stage_name in TRAIN_STAGES:
        assert _extract_model_name(stages[stage_name]["model"]) == expected_model


@pytest.mark.parametrize("recipe_filename", NIMBUS_RECIPES)
def test_nimbus_pipeline_runs_all_stages_end_to_end(
    recipe_filename: str,
    tmp_path: Path,
) -> None:
    """Every Nimbus recipe runs all 6 stages end-to-end and writes expected artifacts."""
    resolved = RecipeLoader().load(RECIPES_DIR / recipe_filename)
    runner = PipelineRunner(resolved, output_root=tmp_path)
    results = runner.run()

    # Exact stage execution order
    assert list(results.keys()) == EXPECTED_STAGE_ORDER

    # Every stage writes its resolved recipe snapshot and train.log
    for stage_name in EXPECTED_STAGE_ORDER:
        stage_dir = runner.stage_dir(stage_name)
        assert (stage_dir / "resolved_recipe.yaml").is_file()
        assert (stage_dir / "train.log").is_file()

    # Preprocess writes manifest.json
    assert (runner.stage_dir("preprocess") / "manifest.json").is_file()

    # Each training stage produces a finite numeric loss and checkpoint.pt
    for stage_name in TRAIN_STAGES:
        loss = results[stage_name]["loss"]
        assert isinstance(loss, (int, float)) and not isinstance(loss, bool)
        assert math.isfinite(float(loss))
        assert (runner.stage_dir(stage_name) / "checkpoint.pt").is_file()

    # Evaluate writes metrics.json with finite numeric metrics
    _assert_finite_metrics(runner.stage_dir("evaluate") / "metrics.json")

    # Visualize writes non-empty viz.png
    viz_path = runner.stage_dir("visualize") / "viz.png"
    assert viz_path.is_file()
    assert viz_path.stat().st_size > 0


def test_nimbus_pipeline_is_deterministic_across_runs(tmp_path: Path) -> None:
    """Running nimbus.yaml twice with separate output roots yields identical stage losses."""
    resolved_a = RecipeLoader().load(RECIPES_DIR / "nimbus.yaml")
    resolved_b = RecipeLoader().load(RECIPES_DIR / "nimbus.yaml")

    results_a = PipelineRunner(resolved_a, output_root=tmp_path / "run_a").run()
    results_b = PipelineRunner(resolved_b, output_root=tmp_path / "run_b").run()

    for stage_name in TRAIN_STAGES:
        assert results_a[stage_name]["loss"] == pytest.approx(
            results_b[stage_name]["loss"],
            rel=1e-6,
            abs=1e-6,
        )


def test_decoder_transformer_prototype_backward_compatibility(tmp_path: Path) -> None:
    """Prototype recipe still loads and runs cleanly with finite loss, metrics.json, and viz.png."""
    prototype_path = RECIPES_DIR / "decoder_transformer_prototype.yaml"
    resolved = RecipeLoader().load(prototype_path)
    runner = PipelineRunner(resolved, output_root=tmp_path)

    enabled_stages = runner.stage_order()
    results = runner.run()

    assert list(results.keys()) == enabled_stages
    assert len(enabled_stages) > 0

    # Verify finite loss on every training stage that reports a loss
    loss_stages = [
        stage_name
        for stage_name, stage_result in results.items()
        if isinstance(stage_result, dict) and "loss" in stage_result
    ]
    assert len(loss_stages) >= 1
    for stage_name in loss_stages:
        loss = results[stage_name]["loss"]
        assert isinstance(loss, (int, float)) and not isinstance(loss, bool)
        assert math.isfinite(float(loss))

    # Verify non-empty metrics.json and viz.png across enabled stages
    metrics_files = [
        runner.stage_dir(stage) / "metrics.json"
        for stage in enabled_stages
        if (runner.stage_dir(stage) / "metrics.json").is_file()
    ]
    assert len(metrics_files) >= 1
    for metrics_path in metrics_files:
        _assert_finite_metrics(metrics_path)

    viz_files = [
        runner.stage_dir(stage) / "viz.png"
        for stage in enabled_stages
        if (runner.stage_dir(stage) / "viz.png").is_file()
    ]
    assert len(viz_files) >= 1
    for viz_path in viz_files:
        assert viz_path.stat().st_size > 0
