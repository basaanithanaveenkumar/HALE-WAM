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
        "You are a strict robot manipulation evaluator watching one camera frame.\n"
        "Task: {instruction}\n"
        "How to evaluate: inspect BOTH robot grippers, the orange bar, the start stand, and the goal stand.\n"
        "Pick the HIGHEST stage (0-9) that is visually TRUE right now:\n"
        "0 arms idle, far from the bar, or moving away\n"
        "1 one or both grippers moving closer, OR bar knocked/dropped off stands\n"
        "2 both grippers aligned near opposite ends of the orange bar\n"
        "3 both grippers touching/closed on the bar, bar still resting on start stand\n"
        "4 orange bar lifted slightly off the start stand\n"
        "5 orange bar clearly suspended high above the start stand\n"
        "6 lifted orange bar moving horizontally toward the goal stand\n"
        "7 orange bar near or directly above the goal stand, still held\n"
        "8 orange bar touching the goal stand, grippers still closed or unstable\n"
        "9 orange bar resting stably on the goal stand with grippers released\n"
        "Be strict: if unsure between two digits, ALWAYS choose the lower digit. "
        "Never reward a dropped bar or drifting arms. Output ONE digit (0-9) only."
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
    #: environment variable holding the Gemini API key (never store secrets in YAML)
    api_key_env: str = "GEMINI_API_KEY"
    #: max parallel HTTP requests for API-backed judges
    max_concurrency: int = Field(4, gt=0)
    #: per-request timeout in seconds for API-backed judges
    timeout_s: float = Field(30.0, gt=0)
    #: max attempts for retryable HTTP errors (429 / 5xx / timeout)
    max_retries: int = Field(4, ge=1)
    #: send side-by-side [START | NOW] composite image to API-backed judges
    use_start_reference: bool = True
