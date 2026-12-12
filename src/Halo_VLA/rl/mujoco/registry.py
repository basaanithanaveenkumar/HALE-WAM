"""The registries of swappable parts: environment backends, simulator scenes and algorithms."""

from __future__ import annotations

from hale_core.registry import NamedRegistry

#: ``env.backend`` -> :class:`~Halo_VLA.rl.mujoco.envs.env_builder.EnvBuilder` subclass
ENV_BACKENDS = NamedRegistry("rl environment backend")
#: robot name in a ``hale_sim`` id (``aloha/<task>``) -> :class:`TaskScene` subclass
TASK_SCENES = NamedRegistry("hale_sim task scene")
#: ``algorithm.type`` -> :class:`~Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm.OnPolicyAlgorithm`
ALGORITHMS = NamedRegistry("rl algorithm")
