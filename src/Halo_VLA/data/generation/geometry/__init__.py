"""Depth-map geometry used by the label pipeline: normals from depth, edge-preserving resizing."""

from Halo_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Halo_VLA.data.generation.geometry.edge_preserving_downsampler import EdgePreservingDownsampler

__all__ = ["DepthNormalEstimator", "EdgePreservingDownsampler"]
