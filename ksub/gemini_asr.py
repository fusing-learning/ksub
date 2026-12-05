"""Cloud ASR: Gemini transcription model with word-level timestamps."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

from ksub import config
from ksub.translate import _api_retry_sleep, _is_transient_api_error
from ksub.types import Word
from ksub.vad import SpeechSpan, remap_concat_words, write_speech_wav

_FILE_ACTIVE_TIMEOUT_S = 120
_REQUEST_TIMEOUT_S = 900
_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


class GeminiAsrError(RuntimeError):
    """An API failure, carrying the HTTP status and Google's error message."""

    def __init__(self, code: int | None, message: str):
        self.code = code
        prefix = f"HTTP {code}: " if code is not None else ""
        super().__init__(f"{prefix}{message}")


_FAILURE_HINTS = {
    400: "request rejected; check the API message above",
    401: "GEMINI_API_KEY is invalid",
    403: "GEMINI_API_KEY lacks access (key restrictions, or billing not enabled for this model)",
    404: "model not found; check GEMINI_ASR_MODEL in ksub/config.py against the current model list",
    429: "quota or rate limit exhausted; wait and re-run, or check billing/credits",
}


@dataclass
class AsrUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def cost_usd(self) -> float:
        return (
            self.input_tokens * config.GEMINI_ASR_RATE_INPUT / 1_000_000
            + self.output_tokens * config.GEMINI_ASR_RATE_OUTPUT / 1_000_000
        )


def check_gemini_asr_prerequisites() -> None:
    try:
        import google.genai  # noqa: F401
    except ImportError:
        print(
            "error: Gemini transcription needs google-genai — pip install 'ksub[gemini]'\n"
            "  (or pass --asr local to use local Whisper)",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "error: GEMINI_API_KEY is not set — required for Gemini transcription\n"
            "  (or pass --asr local to use local Whisper)",
            file=sys.stderr,
        )
        raise SystemExit(1)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def chunk_spans(spans: list[SpeechSpan], max_s: float) -> list[list[SpeechSpan]]:
    """Group spans into chunks whose total length is at most max_s.

    The model truncates timestamped audio past its limit while still reporting
    success, so every chunk must stay under it. A single span longer than
    max_s is cut into max_s pieces.
    """
    pieces: list[SpeechSpan] = []
    for start, end in spans:
        while end - start > max_s:
            pieces.append((start, start + max_s))
            start += max_s
        if end > start:
            pieces.append((start, end))

    chunks: list[list[SpeechSpan]] = []
    current: list[SpeechSpan] = []
    total = 0.0
    for start, end in pieces:
        length = end - start
        if current and total + length > max_s:
            chunks.append(current)
            current, total = [], 0.0
        current.append((start, end))
        total += length
    if current:
        chunks.append(current)
    return chunks


def parse_offset(value: object) -> float:
    """Parse a duration like "1.250s" (or a bare number) into seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1]
    return float(text)


def adapt_gemini_interaction(response: dict) -> list[Word]:
    """Flatten word_info annotations from an interaction into words.json entries."""
    words: list[Word] = []
    for step in response.get("steps") or []:
        for content in step.get("content") or []:
            for annotation in content.get("annotations") or []:
                if annotation.get("type") != "word_info":
                    continue
                word = (annotation.get("text") or "").strip()
                start_raw = annotation.get("start_offset")
                end_raw = annotation.get("end_offset")
                if not word or start_raw is None or end_raw is None:
                    continue
                start = parse_offset(start_raw)
                end = parse_offset(end_raw)
                if start >= end:
                    continue
                words.append({"word": word, "start": start, "end": end})
    words.sort(key=lambda w: w["start"])
    return words


def _create_interaction(body: dict) -> dict:
    """POST to the Interactions REST endpoint and return the raw JSON.

    Raw HTTP on purpose: google-genai 2.10 drops word_info annotations when it
    parses the response into typed models.
    """
    req = urllib.request.Request(
        _INTERACTIONS_URL,
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": os.environ["GEMINI_API_KEY"],
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        # urllib hides the response body, which is where Google explains the error.
        raw = exc.read().decode(errors="replace")
        try:
            message = json.loads(raw)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = raw[:500] or exc.reason
        raise GeminiAsrError(exc.code, str(message)) from None


def _wait_until_active(client, uploaded):
    deadline = time.monotonic() + _FILE_ACTIVE_TIMEOUT_S
    while str(getattr(uploaded, "state", None) or "").upper().endswith("PROCESSING"):
        if time.monotonic() > deadline:
            raise RuntimeError(f"uploaded audio {uploaded.name} stuck in PROCESSING")
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    return uploaded


def _transcribe_file(client, wav_path: Path, usage: AsrUsage) -> list[Word]:
    uploaded = client.files.upload(file=str(wav_path))
    try:
        uploaded = _wait_until_active(client, uploaded)
        response = _create_interaction({
            "model": config.GEMINI_ASR_MODEL,
            "input": [
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": uploaded.mime_type or "audio/wav",
                }
            ],
            "generation_config": {
                "transcription_config": {
                    "language_codes": [config.GEMINI_ASR_LANGUAGE],
                    "mode": {
                        "type": "verbatim",
                        "timestamp_granularities": ["word"],
                    },
                }
            },
        })
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass  # Uploads expire on their own after 48 h.

    status = str(response.get("status") or "")
    if status and not status.lower().endswith("completed"):
        raise RuntimeError(f"transcription ended with status {status}")

    response_usage = response.get("usage") or {}
    usage.input_tokens += response_usage.get("total_input_tokens") or 0
    usage.output_tokens += (response_usage.get("total_output_tokens") or 0) + (
        response_usage.get("total_thought_tokens") or 0
    )
    return adapt_gemini_interaction(response)


def _transcribe_with_retry(client, wav_path: Path, usage: AsrUsage, label: str) -> list[Word]:
    for attempt in range(config.TRANSLATION_API_MAX_RETRIES):
        try:
            return _transcribe_file(client, wav_path, usage)
        except Exception as exc:
            if (
                _is_transient_api_error(exc)
                and attempt < config.TRANSLATION_API_MAX_RETRIES - 1
            ):
                delay = _api_retry_sleep(attempt)
                print(
                    f"{label}: transient API failure ({exc}), retrying in {delay:.0f}s "
                    f"({attempt + 1}/{config.TRANSLATION_API_MAX_RETRIES})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            raise
    raise RuntimeError("transcription retry loop exited without result")


def _fail(label: str, exc: Exception) -> SystemExit:
    code = getattr(exc, "code", None)
    hint = _FAILURE_HINTS.get(code, "see the API message above")
    print(
        f"error: {label} failed: {exc}\n"
        f"  likely cause: {hint}\n"
        "  audio.wav is kept, so re-running resumes at transcription;\n"
        "  pass --asr local to transcribe with local Whisper instead",
        file=sys.stderr,
    )
    return SystemExit(1)


def transcribe_gemini(
    wav_path: Path,
    workdir: Path,
    *,
    speech_spans: list[SpeechSpan] | None = None,
) -> tuple[list[Word], AsrUsage]:
    """Transcribe audio.wav with Gemini, chunked to stay under the timestamp limit."""
    from google import genai

    spans = speech_spans or [(0.0, wav_duration(wav_path))]
    chunks = chunk_spans(spans, config.GEMINI_ASR_MAX_CHUNK_SECONDS)
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta"},
    )

    usage = AsrUsage()
    words: list[Word] = []
    for i, chunk in enumerate(chunks, start=1):
        label = f"Gemini ASR chunk {i}/{len(chunks)}"
        seconds = sum(end - start for start, end in chunk)
        print(f"{label}: uploading {seconds / 60:.1f} min of audio")
        chunk_wav = workdir / f"audio_asr_chunk{i}.wav"
        write_speech_wav(wav_path, chunk_wav, chunk)
        try:
            chunk_words = _transcribe_with_retry(client, chunk_wav, usage, label)
        except Exception as exc:
            raise _fail(label, exc) from None
        finally:
            chunk_wav.unlink(missing_ok=True)
        if not chunk_words:
            print(f"warning: {label} returned no words", file=sys.stderr)
        words.extend(remap_concat_words(chunk_words, chunk))

    if not words:
        print(
            "error: Gemini returned no word timestamps. If the transcript itself is not empty,\n"
            "  the API response format probably changed: compare a raw response with\n"
            "  adapt_gemini_interaction() in ksub/gemini_asr.py (word_info annotations under\n"
            "  steps[].content[].annotations[]). Pass --asr local to use local Whisper meanwhile.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    words.sort(key=lambda w: w["start"])
    return words, usage
