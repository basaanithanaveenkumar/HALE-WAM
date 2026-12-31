"""Tests for FlowRLDiagnosticsMetric."""
from __future__ import annotations

import pytest

from Halo_VLA.core.registry import METRICS
from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric


def test_flow_rl_diagnostics_metric_registered() -> None:
    """FlowRLDiagnosticsMetric is registered under 'flow_rl_diagnostics' in METRICS."""
    assert "flow_rl_diagnostics" in METRICS
    assert METRICS.get("flow_rl_diagnostics") is FlowRLDiagnosticsMetric


def test_flow_rl_diagnostics_metric_running_mean_and_reset() -> None:
    """update() accumulates running means per key and reset() clears all state."""
    metric = FlowRLDiagnosticsMetric()
    assert metric.compute() == {}

    metric.update({"approx_kl": 0.01, "clip_fraction": 0.2})
    metric.update({"approx_kl": 0.03, "clip_fraction": 0.4, "mean_sigma": 0.1})

    result = metric.compute()
    assert result["approx_kl"] == pytest.approx(0.02)
    assert result["clip_fraction"] == pytest.approx(0.3)
    assert result["mean_sigma"] == pytest.approx(0.1)

    metric.reset()
    assert metric.compute() == {}
