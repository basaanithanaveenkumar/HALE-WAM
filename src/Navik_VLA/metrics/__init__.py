"""HALE-WAM metrics: quality, diagnostics, and performance."""

from Navik_VLA.core.base_metric import RoboticsMetricBase
from Navik_VLA.core.registry import METRICS
from Navik_VLA.metrics.diagnostics import count_parameters, log_module_parameters
from Navik_VLA.metrics.quality import (
    ActionChunkAccuracyMetric,
    ActionHorizonErrorMetric,
    ActionL1Metric,
    ActionMSEMetric,
    BoundaryF1,
    GeometryErrors,
    TrajectorySmoothnessMetric,
)
from Navik_VLA.metrics.quality.token_mse_metric import TokenMseMetric
from Navik_VLA.metrics.quality.world_model_psnr_metric import WorldModelPsnrMetric

for _name, _cls in (
    ("token_mse", TokenMseMetric),
    ("world_model_psnr", WorldModelPsnrMetric),
):
    if _name not in METRICS:
        METRICS.add(_name, _cls)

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
    "WorldModelPsnrMetric",
    "count_parameters",
    "log_module_parameters",
]
