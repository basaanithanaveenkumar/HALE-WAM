"""Unit tests for Halo_VLA.metrics from the Wave 3 public API specification."""

import ast
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import Halo_VLA.metrics as metrics_pkg
from Halo_VLA.core.registry import METRICS, RegistryError
from Halo_VLA.metrics import (
    ActionChunkAccuracyMetric,
    ActionL1Metric,
    ActionMSEMetric,
    BoundaryF1,
    GeometryErrors,
    TrajectorySmoothnessMetric,
    count_parameters,
)

EXPECTED_METRICS: dict[str, type] = {
    "action_l1": ActionL1Metric,
    "action_mse": ActionMSEMetric,
    "action_chunk_accuracy": ActionChunkAccuracyMetric,
    "trajectory_smoothness": TrajectorySmoothnessMetric,
    "boundary_f1": BoundaryF1,
    "geometry_errors": GeometryErrors,
}


def _checked_dict(res: dict[str, float]) -> dict[str, float]:
    """Assert compute() returns a non-empty dict[str, float] with finite values."""
    assert isinstance(res, dict) and len(res) > 0
    assert all(isinstance(k, str) and isinstance(v, float) and math.isfinite(v) for k, v in res.items())
    return res


def _has_training_import(module_path: Path, halo_root: Path) -> bool:
    """Return True if module_path contains any AST import from Halo_VLA.training."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    pkg = ["Halo_VLA", *module_path.relative_to(halo_root).parts[:-1]]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[:2] == ["Halo_VLA", "training"] for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: max(0, len(pkg) - node.level + 1)] if node.level else []
            parts = [*base, *(node.module.split(".") if node.module else [])]
            if parts[:2] == ["Halo_VLA", "training"]:
                return True
            if parts == ["Halo_VLA"] and any(a.name == "training" for a in node.names):
                return True
    return False


def test_metrics_public_exports_and_global_registry() -> None:
    """Spec 2 / Section 4: all 6 metrics register in METRICS and match public exports."""
    assert callable(count_parameters)
    for name, expected_cls in EXPECTED_METRICS.items():
        assert isinstance(expected_cls, type) and METRICS.get(name) is expected_cls
        with pytest.raises(RegistryError) as dup_exc:
            METRICS.add(name, expected_cls)
        assert isinstance(dup_exc.value, ValueError)
    with pytest.raises(RegistryError) as missing_exc:
        METRICS.get("__nonexistent_wave3_metric__")
    assert isinstance(missing_exc.value, KeyError)


def test_metrics_import_isolation_and_directory_layout() -> None:
    """Spec 2 / Section 2 & 3: fresh import registers all 6, skips training, obeys layout."""
    keys = tuple(EXPECTED_METRICS.keys())
    script = (
        "import sys\nimport Halo_VLA.metrics\nfrom Halo_VLA.core.registry import METRICS\n"
        f"assert all(METRICS.get(k) is not None for k in {keys!r})\n"
        "assert not [m for m in sys.modules if m.split('.')[:2] == ['Halo_VLA', 'training']]\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    metrics_dir = Path(metrics_pkg.__file__).resolve().parent
    assert all(not _has_training_import(p, metrics_dir.parent) for p in metrics_dir.rglob("*.py"))
    allowed = {"quality", "diagnostics", "performance"}
    for entry in metrics_dir.iterdir():
        if entry.name != "__pycache__" and not entry.name.startswith("."):
            assert entry.name == "__init__.py" if entry.is_file() else entry.name in allowed


def test_action_l1_metric_lifecycle_and_masking() -> None:
    """Spec 2: ActionL1Metric(action_dim=14) supports reset, multi-batch update, mask, compute."""
    torch.manual_seed(11)
    metric = ActionL1Metric(action_dim=14)
    target = torch.randn(2, 4, 14, dtype=torch.float32)
    metric.reset()
    metric.update(target.clone(), target)
    # 1e-6 tolerance accounts for single-precision float32 subtraction and averaging.
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in metric.compute().values())
    metric.reset()
    metric.update(target + 0.2, target)
    metric.update(target - 0.6, target)
    accum = _checked_dict(metric.compute())
    assert any(math.isclose(v, 0.4, rel_tol=1e-5, abs_tol=1e-6) for v in accum.values())
    metric.reset()
    masked_pred = torch.stack([target[0] + 0.25, target[1] + 50.0], dim=0)
    mask = torch.tensor([True, False]).view(2, 1, 1).expand_as(target)
    metric.update(masked_pred, target, mask=mask)
    masked = _checked_dict(metric.compute())
    assert any(math.isclose(v, 0.25, rel_tol=1e-5, abs_tol=1e-6) for v in masked.values())
    assert all(v < 1.0 for v in masked.values())


def test_action_mse_metric_lifecycle_and_masking() -> None:
    """Spec 2: ActionMSEMetric(action_dim=14) accumulates squared errors, masks, and resets."""
    torch.manual_seed(17)
    metric = ActionMSEMetric(action_dim=14)
    target = torch.randn(2, 4, 14, dtype=torch.float32)
    metric.reset()
    metric.update(target + 0.5, target)
    metric.update(target - 1.5, target)
    accum = _checked_dict(metric.compute())
    # Mean of 0.5^2 (0.25) and 1.5^2 (2.25) is 1.25 within float32 precision (1e-5).
    assert any(math.isclose(v, 1.25, rel_tol=1e-5, abs_tol=1e-6) for v in accum.values())
    metric.reset()
    masked_pred = torch.stack([target[0] + 0.5, target[1] + 10.0], dim=0)
    mask = torch.tensor([True, False]).view(2, 1, 1).expand_as(target)
    metric.update(masked_pred, target, mask=mask)
    masked = _checked_dict(metric.compute())
    assert any(math.isclose(v, 0.25, rel_tol=1e-5, abs_tol=1e-6) for v in masked.values())
    assert all(v < 1.0 for v in masked.values())


def test_action_chunk_accuracy_metric_thresholds_and_reset() -> None:
    """Spec 2: ActionChunkAccuracyMetric evaluates accuracy across (0.05, 0.1, 0.2) thresholds."""
    torch.manual_seed(23)
    metric = ActionChunkAccuracyMetric(thresholds=(0.05, 0.1, 0.2))
    target = torch.randn(2, 4, 14, dtype=torch.float32)
    metric.reset()
    metric.update(target.clone(), target)
    # 1e-6 tolerance accounts for float32 ratio division.
    assert all(v == pytest.approx(1.0, abs=1e-6) for v in metric.compute().values())
    metric.reset()
    metric.update(target + 1.0, target)
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in metric.compute().values())
    metric.reset()
    unit_target = torch.zeros(2, 4, 1, dtype=torch.float32)
    metric.update(unit_target + 0.08, unit_target)
    mid = _checked_dict(metric.compute())
    assert len(mid) >= 3 and all(0.0 <= v <= 1.0 for v in mid.values())
    assert any(math.isclose(v, 0.0, abs_tol=1e-6) for v in mid.values())
    assert any(math.isclose(v, 1.0, abs_tol=1e-6) for v in mid.values())


def test_trajectory_smoothness_metric_lifecycle() -> None:
    """Spec 2: TrajectorySmoothnessMetric distinguishes smooth vs oscillatory paths and resets."""
    stationary = torch.ones(2, 8, 14, dtype=torch.float32)
    oscillating = torch.tensor([1.0, -1.0] * 4, dtype=torch.float32).view(1, 8, 1).expand(2, 8, 14)
    fresh = TrajectorySmoothnessMetric()
    fresh.reset()
    fresh.update(stationary)
    smooth_res = _checked_dict(fresh.compute())
    reused = TrajectorySmoothnessMetric()
    reused.update(oscillating.clone(), target=stationary)
    osc_res = _checked_dict(reused.compute())
    assert any(
        not math.isclose(osc_res[k], smooth_res[k], abs_tol=1e-4) for k in smooth_res if k in osc_res
    )
    reused.reset()
    reused.update(stationary)
    assert reused.compute() == pytest.approx(smooth_res, abs=1e-6)


def test_geometry_metrics_and_count_parameters() -> None:
    """Spec 2: BoundaryF1.depth, GeometryErrors.depth_abs_rel, and count_parameters contracts."""
    truth = np.full((32, 32), 3.0, dtype=np.float32)
    truth[8:24, 8:24] = 1.0
    valid = np.ones((32, 32), dtype=bool)
    # 1e-6 tolerance accounts for float32 F1 and relative-error reductions.
    f1_same = BoundaryF1.depth(truth.copy(), truth, valid)
    f1_flat = BoundaryF1.depth(np.full((32, 32), 2.0, dtype=np.float32), truth, valid)
    assert isinstance(f1_same, float) and f1_same == pytest.approx(1.0, abs=1e-6)
    assert isinstance(f1_flat, float) and 0.0 <= f1_flat < f1_same
    abs_same = GeometryErrors.depth_abs_rel(truth.copy(), truth, valid)
    assert isinstance(abs_same, float) and abs_same == pytest.approx(0.0, abs=1e-6)
    flat_truth = np.full((8, 8), 2.0, dtype=np.float32)
    perturbed = np.vstack([np.full((4, 8), 1.5, np.float32), np.full((4, 8), 2.5, np.float32)])
    assert GeometryErrors.depth_abs_rel(perturbed, flat_truth, np.ones((8, 8), dtype=bool)) > 0.0
    torch.manual_seed(31)
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2).requires_grad_(False))
    model.register_buffer("buf", torch.ones(10, dtype=torch.float32))
    counts = count_parameters(model)
    assert counts == {"total": 23, "trainable": 15, "non_trainable": 8}
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in counts.values())
    assert count_parameters(nn.Identity()) == {"total": 0, "trainable": 0, "non_trainable": 0}
