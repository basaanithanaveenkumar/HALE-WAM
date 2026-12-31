"""HALE-WAM metrics: quality, diagnostics, and performance."""

from Halo_VLA.core.base_metric import RoboticsMetricBase
from Halo_VLA.core.registry import METRICS
from Halo_VLA.metrics.diagnostics import count_parameters, log_module_parameters
from Halo_VLA.metrics.quality import (
    ActionChunkAccuracyMetric,
    ActionHorizonErrorMetric,
    ActionL1Metric,
    ActionMSEMetric,
    BoundaryF1,
    GeometryErrors,
    TrajectorySmoothnessMetric,
)
from Halo_VLA.metrics.quality.token_mse_metric import TokenMseMetric

if "token_mse" not in METRICS:
    METRICS.add("token_mse", TokenMseMetric)

__all__ = [
    "ActionChunkAccuracyMetric",
    "ActionHorizonErrorMetric",
    "ActionL1Metric",
    "ActionMSEMetric",
    "BoundaryF1",
    "GeometryErrors",
    "RoboticsMetricBase",
    "TokenMseMetric",
    "TrajectorySmoothnessMetric",
    "count_parameters",
    "log_module_parameters",
]
