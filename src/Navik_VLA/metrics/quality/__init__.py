"""Quality metrics for HALE-WAM, registered in ``Navik_VLA.core.registry.METRICS``."""

from Navik_VLA.core.registry import METRICS
from Navik_VLA.metrics.quality.action_chunk_accuracy_metric import ActionChunkAccuracyMetric
from Navik_VLA.metrics.quality.action_horizon_error_metric import ActionHorizonErrorMetric
from Navik_VLA.metrics.quality.action_l1_metric import ActionL1Metric
from Navik_VLA.metrics.quality.action_mse_metric import ActionMSEMetric
from Navik_VLA.metrics.quality.boundary_f1 import BoundaryF1
from Navik_VLA.metrics.quality.geometry_errors import GeometryErrors
from Navik_VLA.metrics.quality.trajectory_smoothness_metric import TrajectorySmoothnessMetric

for _name, _cls in (
    ("action_l1", ActionL1Metric),
    ("action_horizon_error", ActionHorizonErrorMetric),
    ("next_action_prediction_error", ActionHorizonErrorMetric),
    ("action_mse", ActionMSEMetric),
    ("action_chunk_accuracy", ActionChunkAccuracyMetric),
    ("trajectory_smoothness", TrajectorySmoothnessMetric),
    ("boundary_f1", BoundaryF1),
    ("geometry_errors", GeometryErrors),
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
    "TrajectorySmoothnessMetric",
]
