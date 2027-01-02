"""Tests enforcing the Section 9.1–9.5 configuration directory layout and schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader
from Navik_VLA.data.licensing.license_policy import LicensePolicy

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
CONFIGS_DIR: Path = REPO_ROOT / "configs"

EXPECTED_CONFIG_DIRS: frozenset[str] = frozenset(
    {
        "layers",
        "blocks",
        "models",
        "losses",
        "metrics",
        "data",
        "processing",
        "training",
        "visualization",
        "logging",
        "pipelines",
        "recipes",
    }
)
OPTIONAL_TOP_LEVEL_FILES: frozenset[str] = frozenset({"README.md"})
LEGACY_PICO_PATH_FRAGMENT: str = "outputs/experiments/pico_"
PLACEHOLDER_TOKEN: str = "<from_code>"


def _find_yaml_files(root: Path) -> list[Path]:
    """Return all ``.yaml`` and ``.yml`` files recursively under ``root``."""
    yaml_files = list(root.rglob("*.yaml"))  # standard .yaml files
    yml_files = list(root.rglob("*.yml"))  # alternate .yml files
    return sorted(yaml_files + yml_files)


def _contains_key(obj: Any, target_key: str) -> bool:
    """Return True if ``target_key`` appears as a dict key anywhere in ``obj``."""
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        return any(_contains_key(value, target_key) for value in obj.values())
    if isinstance(obj, list):
        return any(_contains_key(item, target_key) for item in obj)
    return False


def _validate_configs_top_level(configs_dir: Path) -> list[str]:
    """Validate that ``configs_dir`` contains only the 12 Section 9.1 dirs and optional README."""
    violations: list[str] = []
    if not configs_dir.is_dir():
        return [f"Missing configs directory: {configs_dir}"]

    entries = list(configs_dir.iterdir())
    present_dirs = {entry.name for entry in entries if entry.is_dir()}

    missing_dirs = sorted(EXPECTED_CONFIG_DIRS - present_dirs)
    for name in missing_dirs:
        violations.append(f"Missing required Section 9.1 directory: {name}")

    for entry in sorted(entries, key=lambda p: p.name):
        if entry.is_dir():
            if entry.name not in EXPECTED_CONFIG_DIRS:
                violations.append(f"Unexpected top-level directory in configs/: {entry.name}")
        else:
            if entry.name not in OPTIONAL_TOP_LEVEL_FILES:
                violations.append(f"Unexpected top-level file in configs/: {entry.name}")

    return violations


def _validate_model_config(raw_text: str, parsed: Any, source: str) -> list[str]:
    """Validate a Section 9.3 sequential model YAML config and return violation messages."""
    violations: list[str] = []

    if PLACEHOLDER_TOKEN in raw_text:
        violations.append(f"{source}: contains leftover '{PLACEHOLDER_TOKEN}' placeholder")

    if not isinstance(parsed, dict):
        violations.append(f"{source}: top-level YAML must be a mapping")
        return violations

    for required_section in ("defaults", "blocks", "models"):
        if required_section not in parsed or not isinstance(parsed[required_section], dict):
            violations.append(f"{source}: missing or non-mapping top-level '{required_section}'")

    models_section = parsed.get("models")
    if not isinstance(models_section, dict) or not models_section:
        violations.append(f"{source}: 'models' mapping must be non-empty")
        return violations

    for model_name, model_spec in models_section.items():
        if not isinstance(model_spec, dict):
            violations.append(f"{source}: model '{model_name}' must be a mapping")
            continue

        for required_key in ("inputs", "sequence", "outputs"):
            if required_key not in model_spec:
                violations.append(
                    f"{source}: model '{model_name}' missing required key '{required_key}'"
                )

        sequence = model_spec.get("sequence")
        if not isinstance(sequence, list):
            violations.append(f"{source}: model '{model_name}' 'sequence' must be a list")
            continue

        for idx, step in enumerate(sequence):
            if _contains_key(step, "repeat"):
                violations.append(
                    f"{source}: model '{model_name}' sequence[{idx}] uses bare 'repeat' "
                    "(must use 'stack' or 'loop')"
                )

    return violations


def test_configs_top_level_layout_matches_section9() -> None:
    """configs/ must contain only the 12 Section 9.1 directories and optional README.md."""
    violations = _validate_configs_top_level(CONFIGS_DIR)
    assert violations == [], "\n".join(violations)


def test_no_legacy_inherits_or_pico_paths_in_configs() -> None:
    """No YAML under configs/ may use legacy 'inherits:' keys or 'outputs/experiments/pico_'."""
    yaml_files = _find_yaml_files(CONFIGS_DIR)
    assert len(yaml_files) > 0, f"Expected YAML files under {CONFIGS_DIR}"

    violations: list[str] = []
    for path in yaml_files:
        rel_path = str(path.relative_to(REPO_ROOT))
        raw_text = path.read_text(encoding="utf-8")

        if LEGACY_PICO_PATH_FRAGMENT in raw_text:
            violations.append(f"{rel_path}: contains legacy '{LEGACY_PICO_PATH_FRAGMENT}'")

        parsed = yaml.safe_load(raw_text)
        if _contains_key(parsed, "inherits"):
            violations.append(f"{rel_path}: contains legacy 'inherits:' key")

    assert violations == [], "\n".join(violations)


def test_model_configs_follow_section9_sequential_schema() -> None:
    """Every YAML under configs/models/ must conform to the Section 9.3 sequential schema."""
    models_dir = CONFIGS_DIR / "models"
    yaml_files = _find_yaml_files(models_dir)
    assert len(yaml_files) > 0, f"Expected model YAML files under {models_dir}"

    violations: list[str] = []
    for path in yaml_files:
        rel_path = str(path.relative_to(REPO_ROOT))
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
        violations.extend(_validate_model_config(raw_text, parsed, rel_path))

    assert violations == [], "\n".join(violations)


def test_all_recipes_load_cleanly_via_recipe_loader() -> None:
    """Every YAML under configs/recipes/ must load cleanly via RecipeLoader().load(path)."""
    recipes_dir = CONFIGS_DIR / "recipes"
    yaml_files = _find_yaml_files(recipes_dir)
    assert len(yaml_files) > 0, f"Expected recipe YAML files under {recipes_dir}"

    loader = RecipeLoader()
    for path in yaml_files:
        loaded = loader.load(path)
        assert isinstance(loaded, dict), f"Recipe {path} did not load as a dict"
        assert len(loaded) > 0, f"Recipe {path} loaded as an empty dict"


def test_license_policy_yaml_loads_and_enforces_commercial_rules() -> None:
    """configs/data/license_policy.yaml must load and deny commercial-forbidden licenses."""
    policy_path = CONFIGS_DIR / "data" / "license_policy.yaml"
    assert policy_path.is_file(), f"Missing license policy file: {policy_path}"

    policy = LicensePolicy.from_yaml(policy_path)

    # Permissive licenses must be allowed.
    assert policy.is_allowed(["apache-2.0"]) is True
    assert policy.is_allowed(["mit"]) is True
    policy.assert_allowed(["apache-2.0"], source_name="permissive_dataset")

    # Forbidden or empty licenses must be denied.
    assert policy.is_allowed(["CC-BY-NC-4.0"]) is False
    assert policy.is_allowed(["GPL-3.0"]) is False
    assert policy.is_allowed([]) is False
    assert policy.is_allowed(["apache-2.0", "CC-BY-NC-4.0"]) is False

    with pytest.raises(Exception) as exc_nc:
        policy.assert_allowed(["CC-BY-NC-4.0"], source_name="non_commercial_dataset")
    assert type(exc_nc.value).__name__ == "LicenseViolationError"

    with pytest.raises(Exception) as exc_empty:
        policy.assert_allowed([], source_name="unlicensed_dataset")
    assert type(exc_empty.value).__name__ == "LicenseViolationError"


def test_contains_key_detects_nested_inherits() -> None:
    """Recursive key checker must detect 'inherits' at any nesting depth in dicts/lists."""
    assert _contains_key({"inherits": "base.yaml"}, "inherits") is True
    assert _contains_key({"outer": {"inner": {"inherits": "base.yaml"}}}, "inherits") is True
    assert _contains_key({"items": [{"name": "a"}, {"inherits": "b"}]}, "inherits") is True
    assert _contains_key({"outer": [{"base": "x"}], "values": [1, 2, 3]}, "inherits") is False


def test_model_config_validator_rejects_bare_repeat_and_from_code() -> None:
    """Section 9.3 validator must reject bare 'repeat', '<from_code>', and missing sections."""
    valid_config: dict[str, Any] = {
        "defaults": {"dim": 64},
        "blocks": {"encoder": {"type": "mlp"}},
        "models": {
            "demo": {
                "inputs": ["x"],
                "sequence": [
                    {"block": "encoder", "stack": 2},
                    {"block": "encoder", "loop": 3},
                ],
                "outputs": ["y"],
            }
        },
    }
    valid_yaml = yaml.safe_dump(valid_config)
    assert _validate_model_config(valid_yaml, valid_config, "valid.yaml") == []

    # Bare 'repeat' inside a sequence step must be flagged.
    repeat_config: dict[str, Any] = {
        "defaults": {"dim": 64},
        "blocks": {"encoder": {"type": "mlp"}},
        "models": {
            "demo": {
                "inputs": ["x"],
                "sequence": [{"block": "encoder", "repeat": 4}],
                "outputs": ["y"],
            }
        },
    }
    repeat_violations = _validate_model_config(
        yaml.safe_dump(repeat_config), repeat_config, "repeat.yaml"
    )
    assert any("bare 'repeat'" in msg for msg in repeat_violations)

    # Leftover '<from_code>' placeholder must be flagged.
    placeholder_yaml = valid_yaml + "\n# TODO: <from_code>\n"
    placeholder_violations = _validate_model_config(
        placeholder_yaml, valid_config, "placeholder.yaml"
    )
    assert any(PLACEHOLDER_TOKEN in msg for msg in placeholder_violations)

    # Missing required top-level or model keys must be flagged.
    incomplete_config: dict[str, Any] = {"defaults": {}, "models": {"demo": {"inputs": ["x"]}}}
    incomplete_violations = _validate_model_config(
        yaml.safe_dump(incomplete_config), incomplete_config, "incomplete.yaml"
    )
    assert any("blocks" in msg for msg in incomplete_violations)
    assert any("sequence" in msg for msg in incomplete_violations)
    assert any("outputs" in msg for msg in incomplete_violations)


def test_layout_checker_rejects_unexpected_and_missing_entries(tmp_path: Path) -> None:
    """Top-level layout checker must reject unexpected files/dirs and missing required dirs."""
    mock_configs = tmp_path / "configs"
    mock_configs.mkdir()
    for name in EXPECTED_CONFIG_DIRS:
        (mock_configs / name).mkdir()
    (mock_configs / "README.md").write_text("# Configs\n", encoding="utf-8")

    # Valid layout with all 12 dirs + optional README.md passes.
    assert _validate_configs_top_level(mock_configs) == []

    # Unexpected top-level file and directory must be flagged.
    (mock_configs / "legacy.yaml").write_text("a: 1\n", encoding="utf-8")
    (mock_configs / "experiments").mkdir()
    violations = _validate_configs_top_level(mock_configs)
    assert any("legacy.yaml" in msg for msg in violations)
    assert any("experiments" in msg for msg in violations)

    # Missing a required directory must be flagged.
    (mock_configs / "layers").rmdir()
    missing_violations = _validate_configs_top_level(mock_configs)
    assert any("layers" in msg for msg in missing_violations)
