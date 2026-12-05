"""Tests for the Gemini cloud ASR engine (no network)."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ksub import config
from ksub.gemini_asr import (
    GeminiAsrError,
    GeminiTranscriber,
    adapt_gemini_interaction,
    chunk_spans,
    parse_offset,
)
from ksub.types import validate_words


def _response(annotations):
    return {
        "status": "completed",
        "steps": [{"type": "model_output", "content": [{"type": "text", "annotations": annotations}]}],
    }


def test_parse_offset():
    assert parse_offset("0.100s") == 0.1
    assert parse_offset("12s") == 12.0
    assert parse_offset(1.5) == 1.5


def test_adapt_gemini_interaction_dicts():
    resp = _response([
        {"type": "word_info", "text": "반갑습니다", "start_offset": "1.000s", "end_offset": "1.800s"},
        {"type": "word_info", "text": " 안녕하세요", "start_offset": "0.100s", "end_offset": "0.900s"},
        {"type": "url_citation", "url": "https://example.com"},
        {"type": "word_info", "text": "zero", "start_offset": "2.0s", "end_offset": "2.0s"},
        {"type": "word_info", "text": "  ", "start_offset": "3.0s", "end_offset": "3.5s"},
    ])
    words = adapt_gemini_interaction(resp)
    validate_words(words)
    assert words == [
        {"word": "안녕하세요", "start": 0.1, "end": 0.9},
        {"word": "반갑습니다", "start": 1.0, "end": 1.8},
    ]


def test_adapt_gemini_interaction_without_annotations_is_empty():
    resp = {"status": "completed", "steps": [{"content": [{"type": "text", "text": "안녕"}]}]}
    assert adapt_gemini_interaction(resp) == []


def test_chunk_spans_groups_under_limit():
    spans = [(0.0, 400.0), (500.0, 900.0), (1000.0, 1300.0)]
    assert chunk_spans(spans, 900.0) == [
        [(0.0, 400.0), (500.0, 900.0)],
        [(1000.0, 1300.0)],
    ]


def test_chunk_spans_splits_long_span():
    chunks = chunk_spans([(10.0, 2510.0)], 1000.0)
    assert chunks == [[(10.0, 1010.0)], [(1010.0, 2010.0)], [(2010.0, 2510.0)]]
    for chunk in chunks:
        assert sum(end - start for start, end in chunk) <= 1000.0


class FakeFiles:
    def __init__(self):
        self.uploaded: list[str] = []
        self.deleted: list[str] = []

    def upload(self, file):
        self.uploaded.append(file)
        return SimpleNamespace(name=f"files/{len(self.uploaded)}", uri="u", mime_type="audio/wav", state="ACTIVE")

    def delete(self, name):
        self.deleted.append(name)


def _silence_wav(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(seconds * 16000))


def _word_response(text, start, end, tokens=(100, 10)):
    resp = _response([
        {"type": "word_info", "text": text, "start_offset": f"{start}s", "end_offset": f"{end}s"}
    ])
    resp["usage"] = {"total_input_tokens": tokens[0], "total_output_tokens": tokens[1]}
    return resp


def test_transcriber_chunks_remaps_and_reports_cost(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_ASR_MAX_CHUNK_SECONDS", 3.0)
    wav = tmp_path / "audio.wav"
    _silence_wav(wav, 20.0)
    files = FakeFiles()
    responses = iter([_word_response("하나", 0.5, 1.0), _word_response("둘", 0.5, 1.0)])

    transcriber = GeminiTranscriber(
        client=SimpleNamespace(files=files),
        create_interaction=lambda body: next(responses),
    )
    result = transcriber.transcribe(wav, [(2.0, 4.0), (10.0, 12.0)], tmp_path)

    # 4 s of speech under a 3 s limit → two chunks, each mapped back onto the original timeline.
    assert result.words == [
        {"word": "하나", "start": 2.5, "end": 3.0},
        {"word": "둘", "start": 10.5, "end": 11.0},
    ]
    assert len(files.uploaded) == 2
    assert len(files.deleted) == 2
    assert not list(tmp_path.glob("audio_asr_chunk*.wav"))
    assert "200 input tokens" in result.cost_line


def test_transcriber_retries_transient_failures(tmp_path: Path, capsys):
    wav = tmp_path / "audio.wav"
    _silence_wav(wav, 2.0)
    attempts = []

    def flaky(body):
        attempts.append(body)
        if len(attempts) < 3:
            raise GeminiAsrError(503, "overloaded")
        return _word_response("안녕", 0.1, 0.5)

    sleeps: list[float] = []
    transcriber = GeminiTranscriber(
        client=SimpleNamespace(files=FakeFiles()), create_interaction=flaky, sleep=sleeps.append
    )
    result = transcriber.transcribe(wav, None, tmp_path)

    assert [w["word"] for w in result.words] == ["안녕"]
    assert len(attempts) == 3
    assert len(sleeps) == 2
    assert "transient API failure (HTTP 503)" in capsys.readouterr().err


def test_transcriber_fails_fast_on_permanent_error(tmp_path: Path, capsys):
    wav = tmp_path / "audio.wav"
    _silence_wav(wav, 2.0)
    attempts = []

    def forbidden(body):
        attempts.append(body)
        raise GeminiAsrError(403, "permission denied")

    transcriber = GeminiTranscriber(
        client=SimpleNamespace(files=FakeFiles()), create_interaction=forbidden, sleep=lambda s: None
    )
    with pytest.raises(SystemExit):
        transcriber.transcribe(wav, None, tmp_path)

    assert len(attempts) == 1
    err = capsys.readouterr().err
    assert "HTTP 403: permission denied" in err
    assert "--asr local" in err


def test_http_error_surfaces_google_message(monkeypatch):
    import io
    import urllib.error

    from ksub import gemini_asr

    body = json.dumps({"error": {"code": 404, "message": "models/x is not found"}}).encode()
    err = urllib.error.HTTPError("u", 404, "Not Found", {}, io.BytesIO(body))
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with patch("ksub.gemini_asr.urllib.request.urlopen", side_effect=err):
        with pytest.raises(gemini_asr.GeminiAsrError) as info:
            gemini_asr._create_interaction({})
    assert info.value.code == 404
    assert "models/x is not found" in str(info.value)


def test_failure_message_names_cause_and_fallback(capsys):
    from ksub import gemini_asr

    exc = gemini_asr._fail("chunk 1/1", gemini_asr.GeminiAsrError(403, "permission denied"))
    assert isinstance(exc, SystemExit)
    err = capsys.readouterr().err
    assert "HTTP 403: permission denied" in err
    assert "billing" in err
    assert "--asr local" in err
