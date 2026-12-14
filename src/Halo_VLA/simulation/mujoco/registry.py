"""Registries of swappable simulation backends and task scenes."""

from __future__ import annotations

from hale_core.registry import NamedRegistry

ENV_BACKENDS = NamedRegistry("simulation environment backend")
TASK_SCENES = NamedRegistry("hale_sim task scene")
