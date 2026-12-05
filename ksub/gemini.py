"""Gemini API access shared by transcription and translation.

Owns the parts both stages need: the prerequisite check, the client, the
retry policy for transient API failures, and token usage / cost estimates.
"""

from __future__ import annotations

import os
import random
import sys
import time
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from ksub import config

T = TypeVar("T")

# HTTP statuses worth retrying: rate limit and server-side outages.
TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_TEXT = ("unavailable", "rate limit", "deadline exceeded")


def require(purpose: str, alternative: str) -> None:
    """Exit with a clear message unless google-genai is installed and GEMINI_API_KEY is set.

    purpose names what needs Gemini ("transcription"); alternative says how to
    avoid it ("pass --asr local to use local Whisper").
    """
    try:
        import google.genai  # noqa: F401
    except ImportError:
        print(
            f"error: Gemini {purpose} needs google-genai — pip install 'ksub[gemini]'\n"
            f"  (or {alternative})",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            f"error: GEMINI_API_KEY is not set — required for Gemini {purpose}\n"
            f"  (or {alternative})",
            file=sys.stderr,
        )
        raise SystemExit(1)


_clients: dict[str | None, object] = {}


def client(*, api_version: str | None = None):
    """A google-genai client, built once per API version. Call require() first."""
    if api_version not in _clients:
        from google import genai

        kwargs: dict = {"api_key": os.environ["GEMINI_API_KEY"]}
        if api_version:
            kwargs["http_options"] = {"api_version": api_version}
        _clients[api_version] = genai.Client(**kwargs)
    return _clients[api_version]


def is_transient(exc: BaseException) -> bool:
    """Whether an API failure is likely temporary and worth retrying.

    Any exception carrying an HTTP status as .code (google-genai APIError,
    urllib HTTPError, GeminiAsrError) is judged by that status. Network
    failures without a response (timeouts, refused connections) are transient.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code in TRANSIENT_CODES
    if isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError)):
        return True
    if isinstance(exc, ValueError):  # bad JSON etc.: the response arrived, it is just wrong
        return False
    text = str(exc).lower()
    return any(marker in text for marker in _TRANSIENT_TEXT)


def retry_delay(attempt: int, *, jitter: Callable[[float, float], float] = random.uniform) -> float:
    """Exponential backoff (base · 2^attempt, capped), with equal jitter.

    Half the delay is fixed and half random, so the wait never collapses to
    zero while concurrent callers still spread out instead of retrying in step.
    """
    ceiling = min(
        config.API_RETRY_BASE_SECONDS * (2**attempt), config.API_RETRY_MAX_SECONDS
    )
    return ceiling / 2 + jitter(0, ceiling / 2)


def call_with_retry(
    fn: Callable[[], T],
    *,
    label: str,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """Call fn, retrying transient failures with backoff; other errors propagate at once.

    At most config.API_MAX_RETRIES attempts in total; the last failure is re-raised.
    """
    attempts = config.API_MAX_RETRIES
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if not is_transient(exc) or attempt == attempts - 1:
                raise
            delay = retry_delay(attempt)
            code = getattr(exc, "code", None)
            detail = f"HTTP {code}" if isinstance(code, int) else str(exc)[:200]
            print(
                f"{label}: transient API failure ({detail}), retrying in {delay:.0f}s "
                f"({attempt + 1}/{attempts})",
                file=sys.stderr,
            )
            (sleep or time.sleep)(delay)
    raise AssertionError("unreachable")


@dataclass
class Usage:
    """Token counts for one stage; thinking tokens count as output (billed that way)."""

    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0

    def cost_usd(self, rate_input: float, rate_output: float) -> float:
        return (
            self.input_tokens * rate_input / 1_000_000
            + self.output_tokens * rate_output / 1_000_000
        )

    def summary(self, label: str, *, rate_input: float, rate_output: float, model: str) -> str:
        if not (self.input_tokens or self.output_tokens):
            return f"{label}: token usage unavailable"
        return (
            f"{label}: {self.input_tokens:,} input tokens, {self.output_tokens:,} output tokens "
            f"→ est. ${self.cost_usd(rate_input, rate_output):.2f} ({model}; rates in config)"
        )
