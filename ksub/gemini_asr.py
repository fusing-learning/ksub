"""Cloud ASR: Gemini transcription model with word-level timestamps."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from ksub import audio, config, gemini
from ksub.types import Transcript, Word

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


def plan_chunks(
    wav_path: Path, max_s: float, *, search_s: float | None = None
) -> list[tuple[float, float]]:
    """Split the audio into consecutive (start, end) pieces of at most max_s seconds.

    The model truncates timestamped audio past its limit while still reporting
    success, so every piece must stay under it. Each cut goes at the quietest
    moment in the last search_s seconds (at most half a piece) before the
    limit, so it lands between words rather than through one.
    """
    if max_s <= 0:
        raise ValueError(f"chunk limit must be positive, got {max_s}")
    if search_s is None:
        search_s = config.GEMINI_ASR_CUT_SEARCH_SECONDS
    search_s = min(search_s, max_s / 2)
    total = audio.duration(wav_path)
    chunks: list[tuple[float, float]] = []
    start = 0.0
    while total - start > max_s:
        limit = start + max_s
        cut = audio.quietest_point(wav_path, limit - search_s, limit)
        chunks.append((start, cut))
        start = cut
    chunks.append((start, total))
    return chunks


def _shift_words(words: list[Word], start: float, end: float) -> list[Word]:
    """Move a chunk's word times onto the full audio's timeline, inside the chunk."""
    shifted: list[Word] = []
    for w in words:
        w_start = min(max(w["start"] + start, start), end)
        w_end = min(max(w["end"] + start, start), end)
        if w_start < w_end:
            shifted.append({"word": w["word"], "start": w_start, "end": w_end})
    return shifted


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


def _transcribe_file(
    client,
    wav_path: Path,
    usage: gemini.Usage,
    create_interaction: Callable[[dict], dict] = _create_interaction,
) -> list[Word]:
    uploaded = client.files.upload(file=str(wav_path))
    try:
        uploaded = _wait_until_active(client, uploaded)
        response = create_interaction({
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
    usage.add(
        response_usage.get("total_input_tokens"),
        (response_usage.get("total_output_tokens") or 0)
        + (response_usage.get("total_thought_tokens") or 0),
    )
    return adapt_gemini_interaction(response)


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


class GeminiTranscriber:
    """Gemini cloud transcription, chunked to stay under the timestamp limit."""

    name = "gemini"

    def __init__(
        self,
        *,
        client=None,
        create_interaction: Callable[[dict], dict] = _create_interaction,
        sleep: Callable[[float], None] | None = None,
    ):
        self._client = client
        self._create_interaction = create_interaction
        self._sleep = sleep

    def check(self) -> None:
        gemini.require("transcription", "pass --asr local to use local Whisper")

    def transcribe(self, wav: Path, scratch_dir: Path) -> Transcript:
        # The full audio, not VAD speech: Gemini skips non-speech itself, and
        # VAD drops speech that has background music under it.
        chunks = plan_chunks(wav, config.GEMINI_ASR_MAX_CHUNK_SECONDS)
        client = self._client or gemini.client(api_version="v1beta")

        usage = gemini.Usage()
        words: list[Word] = []
        for i, (start, end) in enumerate(chunks, start=1):
            label = f"Gemini ASR chunk {i}/{len(chunks)}"
            print(f"{label}: uploading {(end - start) / 60:.1f} min of audio")
            chunk_wav = scratch_dir / f"audio_asr_chunk{i}.wav"
            audio.write_slice(wav, chunk_wav, start, end)
            try:
                chunk_words = gemini.call_with_retry(
                    lambda: _transcribe_file(client, chunk_wav, usage, self._create_interaction),
                    label=label,
                    sleep=self._sleep,
                )
            except Exception as exc:
                raise _fail(label, exc) from None
            finally:
                chunk_wav.unlink(missing_ok=True)
            if not chunk_words:
                print(f"warning: {label} returned no words", file=sys.stderr)
            words.extend(_shift_words(chunk_words, start, end))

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
        cost_line = usage.summary(
            "Transcription",
            rate_input=config.GEMINI_ASR_RATE_INPUT,
            rate_output=config.GEMINI_ASR_RATE_OUTPUT,
            model=config.GEMINI_ASR_MODEL,
        )
        return Transcript(words, cost_line)
