"""Builds the judge a config asks for."""

from __future__ import annotations

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.rl.config.judge_config import JudgeConfig
from Navik_VLA.rl.vlm_reward import REWARD_JUDGES, RewardJudge
from Navik_VLA.rl.vlm_reward.vlm_model import VlmModel


class JudgeBuilder:
    """Turns :class:`JudgeConfig` plus the task instruction into a :class:`RewardJudge`."""

    def build(self, config: JudgeConfig, instruction: str, device: str) -> RewardJudge:
        """Raises :class:`NavikVLAConfigError` for a name that is not registered."""
        if config.name not in REWARD_JUDGES:
            raise NavikVLAConfigError(
                f"unknown reward judge {config.name!r}; choose from {sorted(REWARD_JUDGES.keys())}"
            )
        cls = REWARD_JUDGES.get(config.name)
        if config.name.startswith("gemini_"):
            from Navik_VLA.rl.vlm_reward.gemini_reward_judge import DEFAULT_MODEL
            from Navik_VLA.rl.vlm_reward.vlm_models import VLM_MODELS

            if "model_id" not in config.model_fields_set:
                model_id = DEFAULT_MODEL
            elif config.model_id in VLM_MODELS:
                raise NavikVLAConfigError(
                    f"model_id {config.model_id!r} is a local VLM alias and cannot be used with "
                    f"{config.name!r}; use a Gemini model such as {DEFAULT_MODEL!r}"
                )
            else:
                model_id = config.model_id
            return cls(
                question=config.question.format(instruction=instruction),
                model_id=model_id,
                api_key_env=config.api_key_env,
                image_size=config.image_size,
                max_concurrency=config.max_concurrency,
                timeout_s=config.timeout_s,
                max_retries=config.max_retries,
                use_start_reference=config.use_start_reference,
            )
        if not config.name.startswith("vlm_"):
            return cls()
        vlm = VlmModel(config.model_id, device, config.batch_size, config.image_size)
        return cls(vlm, config.question.format(instruction=instruction))
