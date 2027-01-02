"""Unit tests for Section 9.4-9.5 PipelineRunner."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from Navik_VLA.core.pipeline.pipeline_runner import PipelineRunner
from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
PROTOTYPE_RECIPE = REPO_ROOT / "configs" / "recipes" / "decoder_transformer_prototype.yaml"


class TestPipelineRunner:
    """Tests for PipelineRunner ordering, path resolution, weight loading, and execution."""

    def test_stage_order_respects_dependencies_and_skips_disabled(
        self, tmp_path: Path
    ) -> None:
        recipe = {
            "name": "order_test",
            "stages": {
                "evaluate": {"enabled": True, "after": ["train"]},
                "disabled_stage": {"enabled": False, "after": []},
                "train": {"enabled": True, "after": ["prepare"]},
                "prepare": {"enabled": True, "after": []},
            },
        }
        runner = PipelineRunner(recipe, output_root=tmp_path)
        assert runner.stage_order() == ["prepare", "train", "evaluate"]

    def test_stage_dir_layout(self, tmp_path: Path) -> None:
        recipe = {"name": "demo_recipe", "stages": {}}
        runner = PipelineRunner(recipe, output_root=tmp_path)
        assert runner.stage_dir("pretrain") == tmp_path / "demo_recipe" / "pretrain"

    def test_load_init_weights_reports_missing_and_unexpected(
        self, tmp_path: Path
    ) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        partial_state = {
            "0.weight": torch.full((4, 4), 0.25),
            "0.bias": torch.zeros(4),
            "extra_unused_param": torch.ones(3),
        }
        ckpt_path = tmp_path / "partial.pt"
        torch.save(partial_state, ckpt_path)

        runner = PipelineRunner({"name": "init_test", "stages": {}}, output_root=tmp_path)
        missing, unexpected = runner.load_init_weights(model, str(ckpt_path))

        assert set(missing) == {"1.weight", "1.bias"}
        assert unexpected == ["extra_unused_param"]
        assert torch.allclose(model[0].weight, torch.full((4, 4), 0.25))

    def test_run_prototype_and_resume(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        resolved = RecipeLoader().load(PROTOTYPE_RECIPE)
        runner = PipelineRunner(resolved, output_root=tmp_path)
        results = runner.run()

        assert isinstance(results, dict)
        stages = runner.stage_order()
        assert len(stages) > 0

        ckpt_files: list[Path] = []
        eval_metric_files: list[Path] = []
        for stage_name in stages:
            sdir = runner.stage_dir(stage_name)
            assert (sdir / "train.log").is_file()
            assert (sdir / "resolved_recipe.yaml").is_file()
            ckpt_files.extend(sdir.rglob("*.pt"))
            eval_metric_files.extend(
                p for p in sdir.rglob("*metric*") if p.is_file()
            )

        assert len(ckpt_files) >= 1
        assert len(eval_metric_files) >= 1

        # Resume cleanly from the saved checkpoint
        resumed_results = runner.run(resume=ckpt_files[0])
        assert isinstance(resumed_results, dict)
