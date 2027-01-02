"""Unit tests for Section 9.5 unified recipe CLI runner."""

from __future__ import annotations

from pathlib import Path

import torch

from Navik_VLA.cli.run import RecipeCliRunner, main

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE_RECIPE = REPO_ROOT / "configs" / "recipes" / "decoder_transformer_prototype.yaml"


class TestRecipeCliRunner:
    """Tests for RecipeCliRunner and main() CLI entrypoint."""

    def test_execute_prototype_recipe(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        runner = RecipeCliRunner()
        results = runner.execute(PROTOTYPE_RECIPE, output_root=tmp_path)
        assert isinstance(results, dict)
        assert len(results) > 0

    def test_main_invalid_recipe_returns_nonzero(self, tmp_path: Path) -> None:
        missing_path = tmp_path / "does_not_exist.yaml"
        exit_code = main(["--config", str(missing_path)])
        assert isinstance(exit_code, int)
        assert exit_code != 0
