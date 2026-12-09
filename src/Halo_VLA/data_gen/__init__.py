"""Ground-truth generation: teacher models that label frames for the world model's targets."""

from Halo_VLA.data_gen.geometry_cache import GeometryCache
from Halo_VLA.data_gen.geometry_encoding import decode_depth, encode_depth
from Halo_VLA.data_gen.teachers import GEOMETRY_TEACHERS, GeometryTeacher

__all__ = ["GEOMETRY_TEACHERS", "GeometryCache", "GeometryTeacher", "decode_depth", "encode_depth"]
