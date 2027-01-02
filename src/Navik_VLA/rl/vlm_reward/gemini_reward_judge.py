"""Google Gemini REST API reward judge for VLM-guided RL (zero local VRAM)."""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
import time
import urllib.error
import urllib.request

from loguru import logger
import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.core.exceptions import NavikVLAConfigError, ModelStateError
from Navik_VLA.rl.vlm_reward.reward_judge import REWARD_JUDGES, RewardJudge

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"
API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_BANNER_HEIGHT = 20


class GeminiRewardJudge(RewardJudge):
    """Scores robot manipulation frames in ``[0, 1]`` using Gemini structured JSON.

    Optionally pairs each current frame side-by-side with its episode START frame
    so the model can judge approach, grasp, lift, carry, and placement visually.
    """

    def __init__(
        self,
        question: str,
        model_id: str = DEFAULT_MODEL,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        image_size: int = 384,
        max_concurrency: int = 4,
        timeout_s: float = 30.0,
        max_retries: int = 4,
        use_start_reference: bool = True,
        http_opener: Callable | None = None,
    ) -> None:
        self._validate_args(image_size, max_concurrency, timeout_s, max_retries)
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise NavikVLAConfigError(
                f"environment variable {api_key_env!r} is missing or empty; "
                f'run: export {api_key_env}="<your_key>"'
            )
        self.question = question
        self.model_id = model_id
        self.api_key_env = api_key_env
        self._api_key = api_key  # never logged or placed in URL query strings
        self.image_size = int(image_size)
        self.max_concurrency = int(max_concurrency)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.use_start_reference = bool(use_start_reference)
        self._http_opener = http_opener or urllib.request.urlopen
        self._reference_frames: list[np.ndarray] | None = None

    @staticmethod
    def _validate_args(image_size: int, max_concurrency: int, timeout_s: float, max_retries: int) -> None:
        if image_size <= 0:
            raise NavikVLAConfigError(f"image_size must be > 0, got {image_size}")
        if max_concurrency <= 0:
            raise NavikVLAConfigError(f"max_concurrency must be > 0, got {max_concurrency}")
        if timeout_s <= 0:
            raise NavikVLAConfigError(f"timeout_s must be > 0, got {timeout_s}")
        if max_retries < 1:
            raise NavikVLAConfigError(f"max_retries must be >= 1, got {max_retries}")

    def set_reference_frames(self, frames: Sequence[np.ndarray] | None) -> None:
        """Store episode START frames (``None`` clears, len 1 broadcasts, len N pairs 1:1)."""
        self._reference_frames = None if frames is None else list(frames)

    def _compose_image(self, current: np.ndarray, reference: np.ndarray | None) -> bytes:
        """Encode current frame (or labeled ``[START | NOW]`` composite) as JPEG bytes."""
        size = (self.image_size, self.image_size)
        resample = Image.Resampling.BILINEAR
        now_img = Image.fromarray(current).convert("RGB").resize(size, resample)
        if self.use_start_reference and reference is not None:
            start_img = Image.fromarray(reference).convert("RGB").resize(size, resample)
            canvas = Image.new("RGB", (self.image_size * 2, self.image_size + _BANNER_HEIGHT), (20, 20, 20))
            canvas.paste(start_img, (0, _BANNER_HEIGHT))
            canvas.paste(now_img, (self.image_size, _BANNER_HEIGHT))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 4), "START", fill=(220, 220, 220))
            draw.text((self.image_size + 8, 4), "NOW", fill=(120, 255, 160))
            output_img = canvas
        else:
            output_img = now_img
        buf = io.BytesIO()
        output_img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _build_payload(self, jpeg_bytes: bytes, has_reference: bool = False) -> dict:
        """Build Gemini ``generateContent`` JSON request with structured output schema."""
        encoded = base64.b64encode(jpeg_bytes).decode("ascii")
        frame_note = (
            "The image shows two side-by-side panels: left START (initial resting scene) and right NOW (current frame to score). "
            if has_reference
            else "Score the shown current frame. "
        )
        prompt_text = (
            f"{self.question}\n{frame_note}"
            "Return JSON matching the schema with score normalized to [0.0, 1.0] (0.0=no progress, 1.0=task completed)."
        )
        schema = {
            "type": "OBJECT",
            "properties": {
                "stage": {"type": "INTEGER", "description": "Discrete task stage from 0 (idle) to 9 (completed)."},
                "score": {"type": "NUMBER", "description": "Overall normalized progress in [0.0, 1.0]."},
                "approach": {"type": "NUMBER", "description": "Approach progress in [0.0, 1.0]."},
                "grasp": {"type": "NUMBER", "description": "Grasp progress in [0.0, 1.0]."},
                "lift": {"type": "NUMBER", "description": "Lift progress in [0.0, 1.0]."},
                "carry": {"type": "NUMBER", "description": "Carry progress in [0.0, 1.0]."},
                "place": {"type": "NUMBER", "description": "Placement progress in [0.0, 1.0]."},
            },
            "required": ["stage", "score"],
        }
        return {
            "contents": [{"parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": encoded}},
                {"text": prompt_text},
            ]}],
            "generationConfig": {
                "temperature": 0.0, "responseMimeType": "application/json", "responseSchema": schema,
            },
        }

    def _parse_score(self, response_data: dict) -> float:
        """Parse structured JSON response into a finite score clamped to ``[0.0, 1.0]``."""
        try:
            text = response_data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ModelStateError(f"malformed Gemini response payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ModelStateError("Gemini response JSON must be an object")
        raw_val = parsed.get("score")
        from_stage = raw_val is None and parsed.get("stage") is not None
        if from_stage:
            raw_val = parsed["stage"]
        if isinstance(raw_val, bool):
            raise ModelStateError(f"Gemini score/stage must be numeric, got bool: {raw_val!r}")
        try:
            value = float(raw_val) / 9.0 if from_stage else float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ModelStateError(f"invalid Gemini score value: {raw_val!r}") from exc
        if not math.isfinite(value):
            raise ModelStateError(f"non-finite Gemini score value: {value!r}")
        return float(max(0.0, min(1.0, value)))

    def _score_one(self, current: np.ndarray, reference: np.ndarray | None) -> float:
        """POST one image to Gemini with exponential backoff on transient errors."""
        url = f"{API_BASE_URL}/{self.model_id}:generateContent"
        has_ref = bool(self.use_start_reference and reference is not None)
        jpeg_bytes = self._compose_image(current, reference)
        payload_dict = self._build_payload(jpeg_bytes, has_reference=has_ref)
        body = json.dumps(payload_dict).encode("utf-8")
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with self._http_opener(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return self._parse_score(payload)
            except urllib.error.HTTPError as exc:
                if exc.code not in _RETRYABLE_HTTP_CODES:
                    raise ModelStateError(f"Gemini HTTP {exc.code} for model {self.model_id!r}") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
            except json.JSONDecodeError as exc:
                raise ModelStateError(f"Gemini returned invalid JSON envelope: {exc}") from exc
            delay = 0.5 * (2**attempt)
            logger.debug("Gemini retry {}/{} after error: {}", attempt + 1, self.max_retries, type(last_error).__name__)
            time.sleep(delay)
        raise ModelStateError(
            f"Gemini request failed after {self.max_retries} attempts for model {self.model_id!r}: "
            f"{type(last_error).__name__}"
        ) from last_error

    def _resolve_references(self, count: int) -> list[np.ndarray | None]:
        """Match stored reference frames to ``count`` current frames."""
        refs = self._reference_frames
        if refs is None:
            return [None] * count
        if len(refs) == 1:
            return [refs[0]] * count
        if len(refs) == count:
            return list(refs)
        raise NavikVLAConfigError(
            f"reference frame count mismatch: got {len(refs)} references for {count} frames"
        )

    def score(self, frames: Sequence[np.ndarray], lifts: Sequence[float]) -> np.ndarray:
        """Ignore simulator ``lifts`` and score ``frames`` concurrently in ``[0, 1]``."""
        del lifts  # vision judge must never read simulator ground truth
        if not frames:
            return np.zeros(0, dtype=np.float32)
        refs = self._resolve_references(len(frames))
        pairs = list(zip(frames, refs))
        if self.max_concurrency == 1 or len(pairs) == 1:
            scores = [self._score_one(curr, ref) for curr, ref in pairs]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(pairs))) as pool:
                scores = list(pool.map(lambda pair: self._score_one(pair[0], pair[1]), pairs))
        return np.asarray(scores, dtype=np.float32)


REWARD_JUDGES.register_module(name="gemini_rating")(GeminiRewardJudge)
