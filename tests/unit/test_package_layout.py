"""The repository layout rules: one installable package, and ``nn`` below ``models``."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "Halo_VLA"
#: packages that ``nn`` building blocks must not depend on
HIGHER_LAYERS = ("Halo_VLA.models", "Halo_VLA.training", "Halo_VLA.deploy", "Halo_VLA.rl", "Halo_VLA.dual_system")
FLAT_ROOTS = ("config", "dataloader", "utils", "exceptions", "models", "training")


def _imports(path: Path) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return names


@pytest.mark.parametrize("path", sorted((PACKAGE / "nn").rglob("*.py")), ids=lambda p: p.name)
def test_nn_does_not_import_higher_layers(path: Path) -> None:
    assert not [name for name in _imports(path) if name.startswith(HIGHER_LAYERS)]


def test_no_flat_root_imports_remain() -> None:
    offenders = [
        f"{path.relative_to(PACKAGE)}: {name}"
        for path in PACKAGE.rglob("*.py")
        for name in _imports(path)
        if name.split(".")[0] in FLAT_ROOTS
    ]
    assert not offenders


def test_nn_files_define_one_class_each() -> None:
    for path in (PACKAGE / "nn").rglob("*.py"):
        classes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)]
        assert len(classes) <= 1, path
