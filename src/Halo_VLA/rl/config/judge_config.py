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
        "You are judging a side-view MuJoCo camera image of a bimanual ALOHA robot arm task: "
        "{instruction} Inspect the orange bar position relative to the grey support post and both grippers. "
        "Rate progress with one digit 0-9: "
        "0 = orange bar resting on or fallen off the grey post, or grippers idle/far away; "
        "3 = both grippers positioned around the bar ends preparing to lift; "
        "5 = bar clearly lifted 1-4 cm above the grey post; "
        "7 = bar held steady 5-9 cm above the grey post; "
        "9 = both grippers holding the orange bar >10 cm high in mid-air above the post. "
        "Answer ONLY with one digit (0-9)."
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
