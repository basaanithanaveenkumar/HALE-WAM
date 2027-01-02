"""Which task to train on, and how its observations and rewards are scaled."""

from __future__ import annotations

from typing import Any

from hale_core.config.sections.common import StrictModel
from pydantic import Field

from Navik_VLA.simulation.config.hale_sim_config import HaleSimConfig


class EnvConfig(StrictModel):
    """``backend: gymnasium`` takes any Gymnasium id (``Hopper-v5``); ``backend: hale_sim`` takes
    ``aloha/<task>`` or ``g1/<task>``."""

    backend: str = "gymnasium"
    id: str = "Hopper-v5"
    #: environments stepped together; every collection holds ``n_steps * num_envs`` steps
    num_envs: int = Field(1, gt=0)
    #: episode length limit; ``None`` keeps the task's own (300 for hale_sim)
    max_episode_steps: int | None = Field(None, gt=0)
    #: extra keyword arguments for ``gymnasium.make``
    make_kwargs: dict[str, Any] = Field(default_factory=dict)
    normalize_observation: bool = True
    #: divide rewards by the running std of the discounted return (step-based algorithms only)
    normalize_reward: bool = True
    clip_observation: float = Field(10.0, gt=0)
    clip_reward: float = Field(10.0, gt=0)
    hale_sim: HaleSimConfig = Field(default_factory=HaleSimConfig)
