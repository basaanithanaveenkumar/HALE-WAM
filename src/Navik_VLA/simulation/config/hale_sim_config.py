"""Settings of the ALOHA and G1 scenes (``env.backend: hale_sim``)."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field

from Navik_VLA.simulation.config.reward_config import RewardConfig


class HaleSimConfig(StrictModel):
    """Where the dataset generator's code is, how actions move the joints, and the reward."""

    #: folder with the generator's ``.py`` files (from ``code_and_configs.zip``)
    sim_dir: str = "outputs/data/sim_code/code"
    #: ``mujoco_menagerie`` checkout with ``aloha/`` and ``unitree_g1/``
    menagerie_dir: str = "outputs/data/mujoco_menagerie"
    #: largest change of a joint target in one step (rad); an action of 1 moves it this far
    action_scale: float = Field(0.05, gt=0)
    #: end the episode as soon as the task succeeds
    terminate_on_success: bool = True
    reward: RewardConfig = Field(default_factory=RewardConfig)
