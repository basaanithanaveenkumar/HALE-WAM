"""Section 10 structure, AST layer-isolation, and registry tests for Navik_VLA.nn."""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS, NamedRegistry, RegistryError

REPO_ROOT = Path(__file__).resolve().parents[2]
NAVIK_ROOT = REPO_ROOT / "src" / "Navik_VLA"
NN_ROOT = NAVIK_ROOT / "nn"

FORBIDDEN_NN_PREFIXES: set[tuple[str, ...]] = {
    ("Navik_VLA", "training"),
    ("Navik_VLA", "dual_system"),
    ("Navik_VLA", "simulation"),
    ("Navik_VLA", "rl"),
}
FORBIDDEN_LAYERS_PREFIXES: set[tuple[str, ...]] = {
    ("Navik_VLA", "nn", "blocks"),
    ("Navik_VLA", "nn", "models"),
}
FORBIDDEN_BLOCKS_PREFIXES: set[tuple[str, ...]] = {("Navik_VLA", "nn", "models")}

EXPECTED_LAYERS: tuple[str, ...] = (
    "multi_head_attention", "head_attention", "patch_embedding", "lora_linear", "rms_norm",
    "qk_norm_attention", "rotary_positional_encoding", "learned_positional_encoding",
    "sinusoidal_time_embedding", "scalar_timestep_embedder",
)
EXPECTED_BLOCKS: tuple[str, ...] = (
    "transformer_block", "dit_block", "temporal_dit_block", "act_flow_block", "feed_forward",
    "qformer_layer", "spatial_context_cross_attn", "gated_cross_attention_block", "deepseek_moe",
    "mot_block", "flow_action_decoder", "state_encoder", "lm_head", "ego_motion_head",
    "repa_projector", "modality_pixel_head", "latent_spatial_prior", "spatial_lifter",
)
EXPECTED_MODELS: tuple[str, ...] = (
    "navik_vlm", "decoder_transformer", "dit", "vision_transformer",
    "mot_transformer", "vita_policy", "rgb_frame_predictor",
)


def _dummy_component() -> None:
    """Stub callable used to verify duplicate registry rejection."""


def _extract_import_targets(
    tree: ast.AST, pkg: tuple[str, ...]
) -> list[tuple[int, tuple[str, ...]]]:
    """Resolve all ast.Import and ast.ImportFrom nodes to full module path tuples."""
    targets: list[tuple[int, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append((node.lineno, tuple(alias.name.split("."))))
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(pkg):
                targets.append((node.lineno, ("<invalid_relative_import>",)))
                continue
            base = pkg[: len(pkg) - node.level + 1] if node.level else ()
            mod = base + (tuple(node.module.split(".")) if node.module else ())
            if mod:
                targets.append((node.lineno, mod))
            for alias in node.names:
                if alias.name != "*":
                    targets.append((node.lineno, (*mod, alias.name)))
    return targets


def _scan_forbidden_imports(
    scan_dir: Path, forbidden_prefixes: set[tuple[str, ...]]
) -> list[str]:
    """Scan all .py files under scan_dir for imports matching forbidden_prefixes."""
    py_files = sorted(scan_dir.rglob("*.py"))
    assert py_files, f"Expected at least one .py file under {scan_dir}"
    violations: list[str] = []
    for py_file in py_files:
        rel_parts = py_file.relative_to(NAVIK_ROOT).parts
        pkg = ("Navik_VLA", *rel_parts[:-1])
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for lineno, target in _extract_import_targets(tree, pkg):
            if target == ("<invalid_relative_import>",) or any(
                target[: len(prefix)] == prefix for prefix in forbidden_prefixes
            ):
                violations.append(f"{'/'.join(rel_parts)}:{lineno} -> {'.'.join(target)}")
    return violations


def _assert_registry_contract(
    module_name: str,
    registry_attr: str,
    registry: NamedRegistry,
    expected_keys: tuple[str, ...],
    other_registries: tuple[NamedRegistry, ...],
) -> None:
    """Verify in-process and fresh-interpreter registration and boundary isolation."""
    importlib.import_module(module_name)
    for key in expected_keys:
        assert callable(registry.get(key)), f"{registry_attr}[{key!r}] must be callable"
        with pytest.raises(RegistryError) as dup_exc:
            registry.add(key, _dummy_component)
        assert isinstance(dup_exc.value, ValueError)
        for other in other_registries:
            with pytest.raises(RegistryError):
                other.get(key)
    with pytest.raises(RegistryError) as missing_exc:
        registry.get(f"__nonexistent_{registry_attr.lower()}_entry__")
    assert isinstance(missing_exc.value, KeyError)

    script = (
        f"import sys\nimport {module_name}\n"
        f"from Navik_VLA.core.registry import {registry_attr}\n"
        f"assert all(callable({registry_attr}.get(k)) for k in {expected_keys!r})\n"
        "bad = {('Navik_VLA', s) for s in ('training', 'dual_system', 'simulation', 'rl')}\n"
        "loaded = [m for m in sys.modules if tuple(m.split('.')[:2]) in bad]\n"
        "assert not loaded, f'Forbidden packages loaded: {loaded}'\n"
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True, env=env
    )
    assert proc.returncode == 0, proc.stderr


def test_nn_directory_contains_strictly_layers_blocks_models_and_init() -> None:
    """Req 1: src/Navik_VLA/nn/ contains strictly layers, blocks, models, and __init__.py."""
    assert NN_ROOT.is_dir(), f"Missing directory: {NN_ROOT}"
    entries = {entry.name for entry in NN_ROOT.iterdir() if entry.name != "__pycache__"}
    assert entries == {"__init__.py", "layers", "blocks", "models"}
    assert (NN_ROOT / "__init__.py").is_file()
    for subdir_name in ("layers", "blocks", "models"):
        subdir = NN_ROOT / subdir_name
        assert subdir.is_dir() and any(subdir.rglob("*.py")), f"Invalid subdir: {subdir}"


def test_legacy_models_directory_does_not_exist() -> None:
    """Req 1: src/Navik_VLA/models/ does NOT exist."""
    legacy_models = NAVIK_ROOT / "models"
    assert not legacy_models.exists() and not legacy_models.is_symlink()


def test_ast_import_scanner_detects_absolute_and_relative_violations() -> None:
    """Req 2: verify AST target resolver handles absolute and relative module/package imports."""
    snippet = "import Navik_VLA.rl.ppo\nfrom .. import blocks\nfrom ...training import t\n"
    parsed = _extract_import_targets(ast.parse(snippet), ("Navik_VLA", "nn", "layers"))
    targets = {target for _, target in parsed}
    assert {("Navik_VLA", "rl", "ppo"), ("Navik_VLA", "nn", "blocks")}.issubset(targets)
    assert ("Navik_VLA", "training", "t") in targets


def test_nn_ast_has_no_outer_package_imports() -> None:
    """Req 2: files under src/Navik_VLA/nn/ never import training, dual_system, simulation, or rl."""
    assert _scan_forbidden_imports(NN_ROOT, FORBIDDEN_NN_PREFIXES) == []


def test_nn_layers_ast_has_no_blocks_or_models_imports() -> None:
    """Req 2: files under src/Navik_VLA/nn/layers/ never import nn.blocks or nn.models."""
    assert _scan_forbidden_imports(NN_ROOT / "layers", FORBIDDEN_LAYERS_PREFIXES) == []


def test_nn_blocks_ast_has_no_models_imports() -> None:
    """Req 2: files under src/Navik_VLA/nn/blocks/ never import nn.models."""
    assert _scan_forbidden_imports(NN_ROOT / "blocks", FORBIDDEN_BLOCKS_PREFIXES) == []


def test_importing_nn_layers_registers_expected_layers() -> None:
    """Req 3: importing Navik_VLA.nn.layers registers all 10 required layers in LAYERS."""
    _assert_registry_contract(
        "Navik_VLA.nn.layers", "LAYERS", LAYERS, EXPECTED_LAYERS, (BLOCKS, MODELS)
    )


def test_importing_nn_blocks_registers_expected_blocks() -> None:
    """Req 3: importing Navik_VLA.nn.blocks registers all 18 required blocks in BLOCKS."""
    _assert_registry_contract(
        "Navik_VLA.nn.blocks", "BLOCKS", BLOCKS, EXPECTED_BLOCKS, (LAYERS, MODELS)
    )


def test_importing_nn_models_registers_expected_models() -> None:
    """Req 3: importing Navik_VLA.nn.models registers all 7 required models in MODELS."""
    _assert_registry_contract(
        "Navik_VLA.nn.models", "MODELS", MODELS, EXPECTED_MODELS, (LAYERS, BLOCKS)
    )
