"""Unit tests for GeminiRewardJudge (CPU-only, mocked HTTP, no network)."""
from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from loguru import logger
from PIL import Image

from Navik_VLA.core.exceptions import NavikVLAConfigError, ModelStateError
from Navik_VLA.rl.vlm_reward.gemini_reward_judge import (
    API_BASE_URL,
    DEFAULT_API_KEY_ENV,
    DEFAULT_MODEL,
    GeminiRewardJudge,
)
from Navik_VLA.rl.vlm_reward.reward_judge import REWARD_JUDGES, RewardJudge


def _make_response_bytes(payload: dict) -> bytes:
    """Wrap a JSON score dict in a Gemini generateContent response envelope."""
    envelope = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps(payload)}],
                }
            }
        ]
    }
    return json.dumps(envelope).encode("utf-8")


def _make_http_response(body: bytes) -> MagicMock:
    """Create a context-manager mock mimicking ``http.client.HTTPResponse``."""
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _make_frame(value: int, size: int = 32) -> np.ndarray:
    """Create a solid RGB uint8 frame with constant channel value."""
    return np.full((size, size, 3), value, dtype=np.uint8)


def _extract_jpeg_from_request(req: urllib.request.Request) -> Image.Image:
    """Find the base64-encoded JPEG image inside a generateContent request body."""
    body = json.loads(req.data.decode("utf-8"))
    found: list[str] = []

    def _walk(node: object) -> None:
        if isinstance(node, str) and node.startswith("/9j/"):
            found.append(node)
        elif isinstance(node, dict):
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(body)
    assert len(found) == 1, f"Expected 1 base64 JPEG in payload, found {len(found)}"
    raw = base64.b64decode(found[0])
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def _make_judge(
    monkeypatch: pytest.MonkeyPatch,
    http_opener,
    *,
    api_key: str = "test-api-key",
    api_key_env: str = DEFAULT_API_KEY_ENV,
    model_id: str = DEFAULT_MODEL,
    image_size: int = 64,
    max_concurrency: int = 4,
    timeout_s: float = 10.0,
    max_retries: int = 3,
    use_start_reference: bool = True,
) -> GeminiRewardJudge:
    """Instantiate a GeminiRewardJudge with a fake API key and mocked opener."""
    monkeypatch.setenv(api_key_env, api_key)
    return GeminiRewardJudge(
        question="Score task progress.",
        model_id=model_id,
        api_key_env=api_key_env,
        image_size=image_size,
        max_concurrency=max_concurrency,
        timeout_s=timeout_s,
        max_retries=max_retries,
        use_start_reference=use_start_reference,
        http_opener=http_opener,
    )


class TestGeminiRewardJudgeConstantsAndRegistry:
    """Verify module constants and registry wiring."""

    def test_defaults(self) -> None:
        assert DEFAULT_MODEL == "gemini-2.5-flash"
        assert DEFAULT_API_KEY_ENV == "GEMINI_API_KEY"
        assert API_BASE_URL == "https://generativelanguage.googleapis.com/v1beta/models"

    def test_registered_in_reward_judges(self) -> None:
        assert REWARD_JUDGES.get("gemini_rating") is GeminiRewardJudge
        assert issubclass(GeminiRewardJudge, RewardJudge)


class TestGeminiRewardJudgeValidation:
    """Verify API key and hyperparameter validation at construction time."""

    def test_missing_api_key_raises_with_export_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(DEFAULT_API_KEY_ENV, raising=False)
        with pytest.raises(NavikVLAConfigError, match=r"export GEMINI_API_KEY="):
            GeminiRewardJudge(question="Score task progress.")

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_empty_api_key_raises_with_export_hint(
        self, monkeypatch: pytest.MonkeyPatch, blank: str
    ) -> None:
        monkeypatch.setenv(DEFAULT_API_KEY_ENV, blank)
        with pytest.raises(NavikVLAConfigError, match=r"export GEMINI_API_KEY="):
            GeminiRewardJudge(question="Score task progress.")

    def test_custom_api_key_env_missing_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CUSTOM_GEMINI_KEY", raising=False)
        with pytest.raises(NavikVLAConfigError):
            GeminiRewardJudge(
                question="Score task progress.",
                api_key_env="CUSTOM_GEMINI_KEY",
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"image_size": 0},
            {"image_size": -16},
            {"max_concurrency": 0},
            {"max_concurrency": -2},
            {"timeout_s": 0.0},
            {"timeout_s": -1.5},
            {"max_retries": 0},
            {"max_retries": -1},
        ],
    )
    def test_invalid_hyperparameters_raise(
        self, monkeypatch: pytest.MonkeyPatch, kwargs: dict
    ) -> None:
        monkeypatch.setenv(DEFAULT_API_KEY_ENV, "test-api-key")
        with pytest.raises(NavikVLAConfigError):
            GeminiRewardJudge(question="Score task progress.", **kwargs)


class TestGeminiRewardJudgeHttpRequest:
    """Verify request URL, headers, method, and payload hygiene."""

    def test_post_url_headers_and_no_key_in_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: list[tuple[urllib.request.Request, float | None]] = []

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            captured.append((req, timeout))
            return _make_http_response(_make_response_bytes({"score": 0.6}))

        judge = _make_judge(
            monkeypatch,
            fake_opener,
            api_key="secret-key-123",
            model_id="gemini-2.5-flash",
            timeout_s=12.5,
        )
        judge.set_reference_frames([_make_frame(30)])
        scores = judge.score([_make_frame(120)], lifts=[0.0])

        assert scores.dtype == np.float32
        assert np.allclose(scores, [0.6], atol=1e-6)
        assert len(captured) == 1

        req, timeout = captured[0]
        assert req.get_method() == "POST"
        assert req.full_url == f"{API_BASE_URL}/gemini-2.5-flash:generateContent"
        assert "secret-key-123" not in req.full_url
        assert "key=" not in req.full_url
        assert req.get_header("X-goog-api-key") == "secret-key-123"
        assert req.get_header("Content-type") == "application/json"
        assert timeout == pytest.approx(12.5)

        body = json.loads(req.data.decode("utf-8"))
        parts = body["contents"][0]["parts"]
        prompt_text = next(p["text"] for p in parts if "text" in p)
        assert "Score task progress." in prompt_text
        assert "[0.0, 1.0]" in prompt_text
        assert "START" in prompt_text
        assert "NOW" in prompt_text

        gen_cfg = body["generationConfig"]
        assert gen_cfg["temperature"] == 0.0
        assert gen_cfg["responseMimeType"] == "application/json"
        props = gen_cfg["responseSchema"]["properties"]
        assert "description" in props["stage"]
        assert "description" in props["score"]

    def test_build_payload_omits_start_now_note_without_reference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judge = _make_judge(monkeypatch, http_opener=lambda req, timeout=None: None)
        payload = judge._build_payload(b"fake-jpeg", has_reference=False)
        parts = payload["contents"][0]["parts"]
        prompt_text = next(p["text"] for p in parts if "text" in p)
        assert "Score task progress." in prompt_text
        assert "[0.0, 1.0]" in prompt_text
        gen_cfg = payload["generationConfig"]
        assert gen_cfg["temperature"] == 0.0
        assert gen_cfg["responseMimeType"] == "application/json"


class TestGeminiRewardJudgeComposeImage:
    """Verify JPEG encoding and single vs side-by-side [START | NOW] layout."""

    def test_single_frame_when_no_reference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judge = _make_judge(
            monkeypatch,
            http_opener=lambda req, timeout=None: None,
            image_size=64,
            use_start_reference=True,
        )
        jpeg = judge._compose_image(_make_frame(100, size=32), reference=None)
        img = Image.open(io.BytesIO(jpeg))
        assert img.format == "JPEG"
        assert img.size == (64, 64)

    def test_composite_frame_when_reference_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judge = _make_judge(
            monkeypatch,
            http_opener=lambda req, timeout=None: None,
            image_size=64,
            use_start_reference=True,
        )
        jpeg = judge._compose_image(
            _make_frame(200, size=32),
            reference=_make_frame(40, size=32),
        )
        img = Image.open(io.BytesIO(jpeg))
        assert img.format == "JPEG"
        assert img.size == (128, 84)  # width = 2 * 64, height = 64 + 20

        arr = np.asarray(img)
        left_mean = float(arr[20:, :64].mean())
        right_mean = float(arr[20:, 64:].mean())
        assert abs(left_mean - 40.0) < 10.0
        assert abs(right_mean - 200.0) < 10.0
        assert left_mean < right_mean

    def test_single_frame_when_reference_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judge = _make_judge(
            monkeypatch,
            http_opener=lambda req, timeout=None: None,
            image_size=64,
            use_start_reference=False,
        )
        jpeg = judge._compose_image(
            _make_frame(200, size=32),
            reference=_make_frame(40, size=32),
        )
        img = Image.open(io.BytesIO(jpeg))
        assert img.format == "JPEG"
        assert img.size == (64, 64)

    def test_compose_image_is_deterministic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judge = _make_judge(
            monkeypatch,
            http_opener=lambda req, timeout=None: None,
            image_size=48,
            use_start_reference=True,
        )
        current = _make_frame(180, size=24)
        reference = _make_frame(30, size=24)
        assert judge._compose_image(current, reference) == judge._compose_image(
            current, reference
        )


class TestGeminiRewardJudgeParseScore:
    """Verify structured JSON parsing, clamping, stage fallback, and error paths."""

    def test_parses_score_and_clamps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        judge = _make_judge(monkeypatch, http_opener=lambda req, timeout=None: None)

        def _wrap(payload: dict) -> dict:
            return json.loads(_make_response_bytes(payload).decode("utf-8"))

        assert judge._parse_score(_wrap({"score": 0.73})) == pytest.approx(0.73)
        assert judge._parse_score(_wrap({"score": 1.5})) == pytest.approx(1.0)
        assert judge._parse_score(_wrap({"score": -0.25})) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ({"stage": 0}, 0.0),
            ({"stage": 3}, 3.0 / 9.0),
            ({"score": None, "stage": 6}, 6.0 / 9.0),
            ({"stage": 9}, 1.0),
        ],
    )
    def test_stage_fallback_when_score_missing_or_none(
        self, monkeypatch: pytest.MonkeyPatch, payload: dict, expected: float
    ) -> None:
        judge = _make_judge(monkeypatch, http_opener=lambda req, timeout=None: None)
        envelope = json.loads(_make_response_bytes(payload).decode("utf-8"))
        assert judge._parse_score(envelope) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "bad_response",
        [
            {},
            {"candidates": []},
            {"candidates": [{"content": {}}]},
            {"candidates": [{"content": {"parts": []}}]},
            {"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"score": "bad"}'}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"score": true}'}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"stage": true}'}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"stage": "bad"}'}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"score": NaN}'}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"score": Infinity}'}]}}]},
            {"candidates": [{"content": {"parts": [{"text": '{"score": -Infinity}'}]}}]},
        ],
    )
    def test_malformed_or_non_finite_raises_model_state_error(
        self, monkeypatch: pytest.MonkeyPatch, bad_response: dict
    ) -> None:
        judge = _make_judge(monkeypatch, http_opener=lambda req, timeout=None: None)
        with pytest.raises(ModelStateError):
            judge._parse_score(bad_response)


class TestGeminiRewardJudgeRetries:
    """Verify transient retry backoff and fail-fast handling for non-retryable errors."""

    @pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
    def test_retries_transient_http_errors(
        self, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        attempts = 0

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise urllib.error.HTTPError(req.full_url, code, "transient", None, None)
            return _make_http_response(_make_response_bytes({"score": 0.42}))

        judge = _make_judge(monkeypatch, fake_opener, max_retries=3)
        with patch("Navik_VLA.rl.vlm_reward.gemini_reward_judge.time.sleep") as sleep_mock:
            scores = judge.score([_make_frame(50)], lifts=[0.0])

        assert attempts == 2
        assert sleep_mock.call_count == 1
        assert np.allclose(scores, [0.42], atol=1e-6)

    @pytest.mark.parametrize(
        "exc",
        [
            urllib.error.URLError("connection reset"),
            TimeoutError("request timed out"),
        ],
    )
    def test_retries_url_and_timeout_errors(
        self, monkeypatch: pytest.MonkeyPatch, exc: Exception
    ) -> None:
        attempts = 0

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise exc
            return _make_http_response(_make_response_bytes({"score": 0.8}))

        judge = _make_judge(monkeypatch, fake_opener, max_retries=3)
        with patch("Navik_VLA.rl.vlm_reward.gemini_reward_judge.time.sleep") as sleep_mock:
            scores = judge.score([_make_frame(50)], lifts=[0.0])

        assert attempts == 2
        assert sleep_mock.call_count == 1
        assert np.allclose(scores, [0.8], atol=1e-6)

    @pytest.mark.parametrize("code", [400, 403])
    def test_fails_fast_on_non_retryable_4xx(
        self, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        attempts = 0

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            nonlocal attempts
            attempts += 1
            raise urllib.error.HTTPError(req.full_url, code, "fatal client error", None, None)

        judge = _make_judge(monkeypatch, fake_opener, max_retries=4)
        with patch("Navik_VLA.rl.vlm_reward.gemini_reward_judge.time.sleep") as sleep_mock:
            with pytest.raises(ModelStateError):
                judge.score([_make_frame(50)], lifts=[0.0])

        assert attempts == 1
        assert sleep_mock.call_count == 0

    def test_raises_after_exhausted_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        attempts = 0

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            nonlocal attempts
            attempts += 1
            raise urllib.error.HTTPError(req.full_url, 503, "unavailable", None, None)

        judge = _make_judge(monkeypatch, fake_opener, max_retries=3)
        with patch("Navik_VLA.rl.vlm_reward.gemini_reward_judge.time.sleep"):
            with pytest.raises(ModelStateError):
                judge.score([_make_frame(50)], lifts=[0.0])

        assert attempts == 3

    @pytest.mark.parametrize("kind", ["http_403", "http_503", "url_error"])
    def test_api_key_not_leaked_in_errors_or_logs(
        self, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        secret = "ultra-secret-gemini-key-xyz"

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            if kind == "http_403":
                raise urllib.error.HTTPError(
                    req.full_url, 403, f"forbidden {secret}", None, None
                )
            if kind == "http_503":
                raise urllib.error.HTTPError(
                    req.full_url, 503, f"unavailable {secret}", None, None
                )
            raise urllib.error.URLError(f"network error {secret}")

        log_messages: list[str] = []
        sink_id = logger.add(log_messages.append, level="DEBUG")
        try:
            judge = _make_judge(
                monkeypatch, fake_opener, api_key=secret, max_retries=2
            )
            with patch("Navik_VLA.rl.vlm_reward.gemini_reward_judge.time.sleep"):
                with pytest.raises(ModelStateError) as exc_info:
                    judge.score([_make_frame(50)], lifts=[0.0])
        finally:
            logger.remove(sink_id)

        assert secret not in str(exc_info.value)
        assert all(secret not in msg for msg in log_messages)


class TestGeminiRewardJudgeScoringAndReferences:
    """Verify empty input, lift independence, reference modes, and concurrency order."""

    def test_empty_frames_returns_empty_float32(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = False

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            nonlocal called
            called = True
            return _make_http_response(_make_response_bytes({"score": 1.0}))

        judge = _make_judge(monkeypatch, fake_opener)
        scores = judge.score([], [])

        assert scores.shape == (0,)
        assert scores.dtype == np.float32
        assert called is False

    def test_ignores_lifts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            return _make_http_response(_make_response_bytes({"score": 0.35}))

        judge = _make_judge(monkeypatch, fake_opener)
        frames = [_make_frame(10), _make_frame(200)]
        scores_low = judge.score(frames, lifts=[0.0, 0.0])
        scores_high = judge.score(frames, lifts=[100.0, -50.0])

        assert np.array_equal(scores_low, scores_high)
        assert np.allclose(scores_low, [0.35, 0.35], atol=1e-6)

    def test_reference_frames_broadcast_pair_and_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        observed_sizes: list[tuple[int, int]] = []
        lock = threading.Lock()

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            img = _extract_jpeg_from_request(req)
            with lock:
                observed_sizes.append(img.size)
            return _make_http_response(_make_response_bytes({"score": 0.5}))

        judge = _make_judge(
            monkeypatch,
            fake_opener,
            image_size=48,
            max_concurrency=1,
            use_start_reference=True,
        )
        frames = [_make_frame(80, size=24), _make_frame(160, size=24)]

        # Broadcast single reference frame
        judge.set_reference_frames([_make_frame(10, size=24)])
        judge.score(frames, lifts=[0.0, 0.0])
        assert observed_sizes == [(96, 68), (96, 68)]

        # 1:1 pairing
        observed_sizes.clear()
        judge.set_reference_frames([_make_frame(10, size=24), _make_frame(20, size=24)])
        judge.score(frames, lifts=[0.0, 0.0])
        assert observed_sizes == [(96, 68), (96, 68)]

        # Clear with None
        observed_sizes.clear()
        judge.set_reference_frames(None)
        judge.score(frames, lifts=[0.0, 0.0])
        assert observed_sizes == [(48, 48), (48, 48)]

    def test_reference_count_mismatch_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judge = _make_judge(
            monkeypatch,
            http_opener=lambda req, timeout=None: _make_http_response(
                _make_response_bytes({"score": 0.5})
            ),
        )
        judge.set_reference_frames([_make_frame(10), _make_frame(20)])
        with pytest.raises(NavikVLAConfigError):
            judge.score([_make_frame(1), _make_frame(2), _make_frame(3)], [0.0, 0.0, 0.0])

    def test_preserves_frame_order_under_concurrency(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame_values = [20, 90, 160, 235]
        expected_scores = [0.1, 0.35, 0.65, 0.9]
        last_finished = threading.Event()

        def fake_opener(req: urllib.request.Request, timeout: float | None = None):
            img = _extract_jpeg_from_request(req)
            mean_val = float(np.asarray(img).mean())
            idx = min(
                range(len(frame_values)),
                key=lambda i: abs(mean_val - frame_values[i]),
            )
            if idx == 0:
                last_finished.wait(timeout=2.0)
            score = expected_scores[idx]
            if idx == 3:
                last_finished.set()
            return _make_http_response(_make_response_bytes({"score": score}))

        judge = _make_judge(
            monkeypatch,
            fake_opener,
            image_size=32,
            max_concurrency=4,
            use_start_reference=False,
        )
        frames = [_make_frame(v, size=16) for v in frame_values]
        scores = judge.score(frames, lifts=[0.0] * len(frames))

        assert scores.dtype == np.float32
        assert scores.shape == (4,)
        assert np.allclose(scores, expected_scores, atol=1e-6)
        assert last_finished.is_set()
