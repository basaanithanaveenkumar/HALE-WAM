"""Abstract metric interface re-exporting ``RoboticsMetricBase`` as ``Metric``."""

from __future__ import annotations

from Navik_VLA.core.base_metric import RoboticsMetricBase

Metric = RoboticsMetricBase  # Section 9 interface alias preserving Section 8 contract

__all__ = ["Metric", "RoboticsMetricBase"]
