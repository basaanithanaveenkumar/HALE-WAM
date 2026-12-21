"""Ground-truth generation: teacher models that label frames for the world model's targets."""

from Halo_VLA.data.generation.geometry_cache import GeometryCache
from Halo_VLA.data.generation.geometry_encoding import decode_depth, encode_depth
from Halo_VLA.data.generation.teachers import GEOMETRY_TEACHERS, GeometryTeacher

__all__ = ["GEOMETRY_TEACHERS", "GeometryCache", "GeometryTeacher", "decode_depth", "encode_depth"]
