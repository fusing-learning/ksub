"""Tests for the shared Gemini module: retry policy, transient errors, usage."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from ksub import config, gemini
from ksub.gemini_asr import GeminiAsrError


class Coded(Exception):
    def __init__(self, code):
        super().__init__(f"status {code}")
        self.code = code


@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
def test_transient_status_codes(code):
    assert gemini.is_transient(Coded(code))


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_status_codes(code):
    assert not gemini.is_transient(Coded(code))


def test_transient_judged_by_code_not_message():
    # The old check matched "500" anywhere in the message.
    assert not gemini.is_transient(ValueError("batch of 500 cues is unavailable"))
    assert not gemini.is_transient(RuntimeError("translated 500 cues"))


def test_network_failures_are_transient():
    assert gemini.is_transient(TimeoutError("read timed out"))
    assert gemini.is_transient(urllib.error.URLError("connection refused"))
    assert gemini.is_transient(ConnectionResetError())


def test_asr_and_http_errors_use_their_status():
    assert gemini.is_transient(GeminiAsrError(503, "overloaded"))
    assert not gemini.is_transient(GeminiAsrError(404, "model not found"))
    http = urllib.error.HTTPError("u", 429, "Too Many", {}, io.BytesIO(b""))
    assert gemini.is_transient(http)


def test_genai_server_error_is_transient():
    errors = pytest.importorskip("google.genai.errors")
    exc = errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}
    )
    assert gemini.is_transient(exc)


def test_retry_delay_grows_and_caps_with_jitter():
    high = [gemini.retry_delay(a, jitter=lambda lo, hi: hi) for a in range(8)]
    low = [gemini.retry_delay(a, jitter=lambda lo, hi: lo) for a in range(8)]
    assert high[:4] == [5, 10, 20, 40]
    assert max(high) == config.API_RETRY_MAX_SECONDS
    assert low[0] == 2.5  # never collapses to zero
    assert all(lo == hi / 2 for lo, hi in zip(low, high))


def test_call_with_retry_recovers():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise Coded(503)
        return "ok"

    sleeps: list[float] = []
    assert gemini.call_with_retry(flaky, label="x", sleep=sleeps.append) == "ok"
    assert len(sleeps) == 2


def test_call_with_retry_gives_up_after_the_limit(capsys):
    calls = []

    def always_down():
        calls.append(1)
        raise Coded(503)

    with pytest.raises(Coded):
        gemini.call_with_retry(always_down, label="batch 1", sleep=lambda s: None)
    assert len(calls) == config.API_MAX_RETRIES
    assert f"({config.API_MAX_RETRIES - 1}/{config.API_MAX_RETRIES})" in capsys.readouterr().err


def test_call_with_retry_does_not_retry_permanent_errors():
    calls = []

    def bad_key():
        calls.append(1)
        raise Coded(401)

    with pytest.raises(Coded):
        gemini.call_with_retry(bad_key, label="x", sleep=lambda s: None)
    assert len(calls) == 1


def test_call_with_retry_does_not_retry_bad_json():
    calls = []

    def garbled():
        calls.append(1)
        raise json.JSONDecodeError("bad", "doc", 0)

    with pytest.raises(json.JSONDecodeError):
        gemini.call_with_retry(garbled, label="x", sleep=lambda s: None)
    assert len(calls) == 1


def test_require_explains_missing_key(monkeypatch, capsys):
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        gemini.require("transcription", "pass --asr local to use local Whisper")
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY is not set" in err
    assert "--asr local" in err


def test_usage_summary():
    usage = gemini.Usage()
    assert usage.summary("Translation", rate_input=1, rate_output=1, model="m") == (
        "Translation: token usage unavailable"
    )
    usage.add(1_000_000, None)
    usage.add(None, 1_000_000)
    line = usage.summary("Translation", rate_input=0.3, rate_output=2.5, model="m")
    assert "1,000,000 input tokens" in line
    assert "est. $2.80" in line
