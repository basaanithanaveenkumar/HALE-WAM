"""Registered depth-and-normal teachers."""

from hale_core.registry import NamedRegistry

from Navik_VLA.data.generation.teachers.geometry_labels import GeometryLabels
from Navik_VLA.data.generation.teachers.geometry_teacher import GeometryTeacher

#: Name -> teacher class: ``"da3"`` (default), ``"moge2"``.
GEOMETRY_TEACHERS = NamedRegistry("geometry teacher")

from Navik_VLA.data.generation.teachers.da3_teacher import DA3Teacher  # noqa: E402  (registers "da3")
from Navik_VLA.data.generation.teachers.moge_teacher import MoGeTeacher  # noqa: E402  (registers "moge2")
from Navik_VLA.data.generation.teachers.simulator_labels import SimulatorLabels  # noqa: E402  (registers "sim")
from Navik_VLA.data.generation.teachers.tiled_geometry_teacher import TiledGeometryTeacher  # noqa: E402

__all__ = [
    "DA3Teacher",
    "GEOMETRY_TEACHERS",
    "GeometryLabels",
    "GeometryTeacher",
    "MoGeTeacher",
    "SimulatorLabels",
    "TiledGeometryTeacher",
]
