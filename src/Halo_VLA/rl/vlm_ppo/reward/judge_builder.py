"""Builds the judge a config asks for."""

from __future__ import annotations

from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.rl.vlm_ppo.config.judge_config import JudgeConfig
from Halo_VLA.rl.vlm_ppo.reward import REWARD_JUDGES, RewardJudge
from Halo_VLA.rl.vlm_ppo.reward.vlm_model import VlmModel


class JudgeBuilder:
    """Turns :class:`JudgeConfig` plus the task instruction into a :class:`RewardJudge`."""

    def build(self, config: JudgeConfig, instruction: str, device: str) -> RewardJudge:
        """Raises :class:`HaloVLAConfigError` for a name that is not registered."""
        if config.name not in REWARD_JUDGES:
            raise HaloVLAConfigError(
                f"unknown reward judge {config.name!r}; choose from {sorted(REWARD_JUDGES.keys())}"
            )
        cls = REWARD_JUDGES.get(config.name)
        if not config.name.startswith("vlm_"):
            return cls()
        vlm = VlmModel(config.model_id, device, config.batch_size, config.image_size)
        return cls(vlm, config.question.format(instruction=instruction))
