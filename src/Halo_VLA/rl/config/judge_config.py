"""VLM reward judge schema and reward-shaping hyperparameters."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class JudgeConfig(StrictModel):
    """``name`` selects a class from the reward-judge registry."""

    name: str = "vlm_rating"
    #: a ``VLM_MODELS`` alias (``smolvlm2_256m``, ``qwen2_5_vl_3b``, ``qwen3-vl-2b``) or a Hub id
    model_id: str = "smolvlm2_256m"
    #: ``{instruction}`` is replaced by the task instruction
    question: str = (
        "You score a robot manipulation camera frame. Task: {instruction}\n"
        "Return the highest stage (0-9) clearly true right now:\n"
        "0 no approach\n"
        "1 approaching the object, or object dropped\n"
        "2 gripper aligned for grasp\n"
        "3 grasp closed, object still supported\n"
        "4 object just off the support\n"
        "5 object clearly lifted\n"
        "6 moving toward the goal\n"
        "7 near the goal\n"
        "8 at the goal, still held or unstable\n"
        "9 task completed and stable\n"
        "If unsure between two stages, choose the lower. Output one digit only."
    )
    #: query the judge every this many steps; the score is the reward of those steps
    every_steps: int = Field(5, gt=0)
    batch_size: int = Field(8, gt=0)
    #: frames are resized to this before the VLM sees them (smaller is faster)
    image_size: int = Field(224, gt=0)
    #: subtract resting-scene VLM bias so idle poses do not collect positive reward
    baseline_score: float = Field(0.0, ge=0.0, le=1.0)
    #: weight on consecutive look progress (score_t - score_{t-1})
    progress_weight: float = Field(0.0, ge=0.0)
