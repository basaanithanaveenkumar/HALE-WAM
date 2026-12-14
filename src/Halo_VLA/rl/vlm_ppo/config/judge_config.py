"""Which reward judge to use."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class JudgeConfig(StrictModel):
    """``name`` selects a class from the reward-judge registry."""

    name: str = "vlm_rating"
    #: a ``VLM_MODELS`` alias (``lfm3_vl_2b``, ``qwen2_5_vl_3b``, ``smolvlm2_256m``) or a Hub id
    model_id: str = "lfm3_vl_2b"
    #: ``{instruction}`` is replaced by the task instruction
    question: str = (
        "Task: {instruction} Rate the current height of the orange bar from 0 (resting on the "
        "post) to 9 (lifted very high). Answer with one digit."
    )
    #: query the judge every this many steps; the score is the reward of those steps
    every_steps: int = Field(5, gt=0)
    batch_size: int = Field(8, gt=0)
    #: frames are resized to this before the VLM sees them (smaller is faster)
    image_size: int = Field(224, gt=0)
