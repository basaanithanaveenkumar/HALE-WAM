"""Diagnostic accumulator for flow-matching RL post-training metrics."""

from __future__ import annotations

from Halo_VLA.core.registry import METRICS


class FlowRLDiagnosticsMetric:
    """Tracks running means of flow-RL training diagnostics across update iterations.

    Registered under ``"flow_rl_diagnostics"`` in :data:`Halo_VLA.core.registry.METRICS`
    so YAML configs can select which RL diagnostics appear in console/``train.log`` vs TensorBoard.
    """

    name = "flow_rl_diagnostics"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear accumulated diagnostic sums and sample counts."""
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, metrics: dict[str, float]) -> None:
        """Accumulate one iteration or minibatch dictionary of scalar diagnostics."""
        for key, value in metrics.items():
            scalar = float(value)
            self._totals[key] = self._totals.get(key, 0.0) + scalar
            self._counts[key] = self._counts.get(key, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return mean diagnostic values across all recorded updates."""
        return {
            key: self._totals[key] / max(1, self._counts[key])
            for key in sorted(self._totals)
        }


if "flow_rl_diagnostics" not in METRICS:
    METRICS.add("flow_rl_diagnostics", FlowRLDiagnosticsMetric)
