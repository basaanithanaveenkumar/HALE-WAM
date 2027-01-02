"""Unit tests for Section 9.5 RecipeLoader."""

from __future__ import annotations

from pathlib import Path

import pytest

from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
PROTOTYPE_RECIPE = REPO_ROOT / "configs" / "recipes" / "decoder_transformer_prototype.yaml"
VARIANT_RECIPE = REPO_ROOT / "configs" / "recipes" / "decoder_transformer_variant.yaml"


class TestRecipeLoader:
    """Tests for RecipeLoader loading, inheritance, validation, and snapshotting."""

    def test_loads_prototype_recipe(self) -> None:
        loader = RecipeLoader()
        resolved = loader.load(PROTOTYPE_RECIPE)
        assert isinstance(resolved, dict)
        assert "stages" in resolved
        assert len(resolved["stages"]) > 0
        assert "base" not in resolved
        assert "overrides" not in resolved

    def test_loads_variant_without_mutating_base(self) -> None:
        loader = RecipeLoader()
        base_before = loader.load(PROTOTYPE_RECIPE)
        variant = loader.load(VARIANT_RECIPE)
        base_after = loader.load(PROTOTYPE_RECIPE)

        assert isinstance(variant, dict)
        assert "base" not in variant
        assert "overrides" not in variant
        assert base_before == base_after
        assert variant != base_before

    def test_detects_circular_base_inheritance(self, tmp_path: Path) -> None:
        recipe_a = tmp_path / "a.yaml"
        recipe_b = tmp_path / "b.yaml"
        recipe_a.write_text(f"base: {recipe_b}\n", encoding="utf-8")
        recipe_b.write_text(f"base: {recipe_a}\n", encoding="utf-8")

        loader = RecipeLoader()
        with pytest.raises(Exception) as exc_info:
            loader.load(recipe_a)
        assert type(exc_info.value).__name__ == "CycleError"

    def test_detects_duplicate_yaml_keys(self, tmp_path: Path) -> None:
        dup_recipe = tmp_path / "duplicate.yaml"
        dup_recipe.write_text(
            "name: test_dup\nname: test_dup_again\nstages: {}\n",
            encoding="utf-8",
        )

        loader = RecipeLoader()
        with pytest.raises(Exception) as exc_info:
            loader.load(dup_recipe)
        assert type(exc_info.value).__name__ == "ConfigSchemaError"

    def test_save_resolved_reloads_cleanly(self, tmp_path: Path) -> None:
        loader = RecipeLoader()
        resolved = loader.load(VARIANT_RECIPE)

        snapshot_path = tmp_path / "resolved_recipe.yaml"
        written = loader.save_resolved(resolved, snapshot_path)
        assert written == snapshot_path
        assert snapshot_path.is_file()

        reloaded = loader.load(snapshot_path)
        assert "base" not in reloaded
        assert "overrides" not in reloaded
        assert reloaded == resolved
