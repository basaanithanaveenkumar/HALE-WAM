"""Registered depth-and-normal teachers."""

from hale_core.registry import NamedRegistry

from Halo_VLA.data_gen.teachers.geometry_teacher import GeometryTeacher

#: Name -> teacher class, e.g. ``"moge2"``.
GEOMETRY_TEACHERS = NamedRegistry("geometry teacher")

from Halo_VLA.data_gen.teachers.moge_teacher import MoGeTeacher  # noqa: E402,F401  (registers "moge2")

__all__ = ["GEOMETRY_TEACHERS", "GeometryTeacher", "MoGeTeacher"]
