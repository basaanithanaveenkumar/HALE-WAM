"""Unit tests for Navik_VLA.losses from the Wave 2 public API specification."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import Navik_VLA.losses as losses_pkg
from Navik_VLA.core.registry import LOSSES, RegistryError
from Navik_VLA.losses import (
    GeometryLoss,
    MultiScaleDerivativeLoss,
    OpticalFlowLoss,
    TemporalGradientMatchingLoss,
    VitaLoss,
    residual_penalty,
)

EXPECTED_LOSSES: dict[str, object] = {
    "geometry_loss": GeometryLoss,
    "multi_scale_derivative_loss": MultiScaleDerivativeLoss,
    "optical_flow_loss": OpticalFlowLoss,
    "temporal_gradient_matching_loss": TemporalGradientMatchingLoss,
    "vita_loss": VitaLoss,
    "residual_penalty": residual_penalty,
}

EXPECTED_EXPORT_NAMES: set[str] = {
    "GeometryLoss",
    "MultiScaleDerivativeLoss",
    "OpticalFlowLoss",
    "TemporalGradientMatchingLoss",
    "VitaLoss",
    "residual_penalty",
}


def _dummy_loss() -> float:
    """Fallback callable used to test duplicate registry rejection."""
    return 0.0


def _has_training_import(module_path: Path, navik_root: Path) -> bool:
    """Return True if module_path contains any AST import from Navik_VLA.training."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    pkg = ["Navik_VLA", *module_path.relative_to(navik_root).parts[:-1]]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[:2] == ["Navik_VLA", "training"] for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: max(0, len(pkg) - node.level + 1)] if node.level else []
            parts = [*base, *(node.module.split(".") if node.module else [])]
            if parts[:2] == ["Navik_VLA", "training"]:
                return True
            if parts == ["Navik_VLA"] and any(a.name == "training" for a in node.names):
                return True
    return False


def test_losses_public_exports_and_types() -> None:
    """Spec 1: all 5 loss classes and residual_penalty are exported and callable."""
    loss_classes = (
        GeometryLoss,
        MultiScaleDerivativeLoss,
        OpticalFlowLoss,
        TemporalGradientMatchingLoss,
        VitaLoss,
    )
    for loss_cls in loss_classes:
        assert isinstance(loss_cls, type) and callable(loss_cls)
    assert callable(residual_penalty)
    for export_name in EXPECTED_EXPORT_NAMES:
        assert hasattr(losses_pkg, export_name)
    if hasattr(losses_pkg, "__all__"):
        assert EXPECTED_EXPORT_NAMES.issubset(set(losses_pkg.__all__))


def test_losses_registered_in_global_registry() -> None:
    """Spec 1 / Section 4: all 6 losses are registered in LOSSES and match public exports."""
    for registered_name, expected_symbol in EXPECTED_LOSSES.items():
        assert LOSSES.get(registered_name) is expected_symbol


def test_losses_registry_rejects_duplicates_and_unknown_names() -> None:
    """Spec 1 / Section 4: LOSSES rejects duplicate registrations and unknown keys."""
    for registered_name, expected_symbol in EXPECTED_LOSSES.items():
        with pytest.raises(RegistryError) as dup_exc:
            LOSSES.add(registered_name, _dummy_loss)
        assert isinstance(dup_exc.value, ValueError)
        assert LOSSES.get(registered_name) is expected_symbol

    with pytest.raises(RegistryError) as missing_exc:
        LOSSES.get("__nonexistent_wave2_loss__")
    assert isinstance(missing_exc.value, KeyError)

    with pytest.raises(RegistryError) as case_exc:
        LOSSES.get("Geometry_Loss")
    assert isinstance(case_exc.value, KeyError)


def test_fresh_import_registers_losses_without_importing_training() -> None:
    """Spec 1 / Section 3: fresh Navik_VLA.losses import registers all 6 and skips training."""
    script = (
        "import sys\n"
        "import Navik_VLA.losses as losses\n"
        "from Navik_VLA.core.registry import LOSSES\n"
        "mapping = {\n"
        "    'geometry_loss': 'GeometryLoss',\n"
        "    'multi_scale_derivative_loss': 'MultiScaleDerivativeLoss',\n"
        "    'optical_flow_loss': 'OpticalFlowLoss',\n"
        "    'temporal_gradient_matching_loss': 'TemporalGradientMatchingLoss',\n"
        "    'vita_loss': 'VitaLoss',\n"
        "    'residual_penalty': 'residual_penalty',\n"
        "}\n"
        "for key, attr in mapping.items():\n"
        "    assert LOSSES.get(key) is getattr(losses, attr), key\n"
        "bad = [m for m in sys.modules if m.split('.')[:2] == ['Navik_VLA', 'training']]\n"
        "assert not bad, f'Unexpected training imports: {bad}'\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_losses_package_ast_has_no_training_imports() -> None:
    """Spec 1 / Section 3: no file inside Navik_VLA/losses/ imports from Navik_VLA.training."""
    losses_dir = Path(losses_pkg.__file__).resolve().parent
    py_files = sorted(losses_dir.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        assert not _has_training_import(py_file, losses_dir.parent), f"Training import in {py_file}"


def test_losses_directory_layout_follows_structure_spec() -> None:
    """Section 2: Navik_VLA/losses/ contains only __init__.py and allowed non-empty subfolders."""
    losses_dir = Path(losses_pkg.__file__).resolve().parent
    allowed_subdirs = {"objectives", "regularizers", "composite"}
    for entry in losses_dir.iterdir():
        if entry.name == "__pycache__" or entry.name.startswith("."):
            continue
        if entry.is_file():
            assert entry.name == "__init__.py", f"Unexpected top-level file: {entry.name}"
        elif entry.is_dir():
            assert entry.name in allowed_subdirs, f"Unexpected losses subfolder: {entry.name}"
            assert any(entry.rglob("*.py")), f"Empty losses subfolder: {entry.name}"
