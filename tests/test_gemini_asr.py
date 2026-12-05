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
    _shift_words,
    adapt_gemini_interaction,
    parse_offset,
    plan_chunks,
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


def _tone_wav(path: Path, seconds: float, quiet: list[tuple[float, float]] = ()) -> None:
    """A loud square wave with silent stretches at the given (start, end) seconds."""
    rate = 16000
    frames = bytearray()
    for n in range(int(seconds * rate)):
        t = n / rate
        loud = not any(a <= t < b for a, b in quiet)
        value = (8000 if (n // 20) % 2 else -8000) if loud else 0
        frames += value.to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))


def test_plan_chunks_short_audio_is_one_chunk(tmp_path: Path):
    wav = tmp_path / "a.wav"
    _tone_wav(wav, 5.0)
    assert plan_chunks(wav, 10.0) == [(0.0, 5.0)]


def test_plan_chunks_cuts_at_the_quiet_moment_before_the_limit(tmp_path: Path):
    wav = tmp_path / "a.wav"
    # Cut 1 is searched in 6–10 s, cut 2 in 13.1–17.1 s (10 s after cut 1).
    _tone_wav(wav, 25.0, quiet=[(7.0, 7.4), (15.0, 15.4)])
    chunks = plan_chunks(wav, 10.0, search_s=4.0)

    assert len(chunks) == 3
    assert 7.0 < chunks[1][0] < 7.4  # inside the first silent gap
    assert 15.0 < chunks[2][0] < 15.4  # inside the second
    assert chunks[-1][1] == 25.0
    assert all(b - a <= 10.0 for a, b in chunks)
    assert all(left[1] == right[0] for left, right in zip(chunks, chunks[1:]))


def test_plan_chunks_exactly_at_the_limit_is_one_chunk(tmp_path: Path):
    wav = tmp_path / "a.wav"
    _tone_wav(wav, 10.0)
    assert plan_chunks(wav, 10.0) == [(0.0, 10.0)]


def test_plan_chunks_search_window_is_at_most_half_a_chunk(tmp_path: Path):
    wav = tmp_path / "a.wav"
    _tone_wav(wav, 25.0, quiet=[(1.0, 1.4)])  # quiet, but far too early to cut at
    chunks = plan_chunks(wav, 10.0, search_s=60.0)
    assert chunks[0][1] >= 5.0
    assert all(b - a <= 10.0 for a, b in chunks)


def test_plan_chunks_rejects_non_positive_limit(tmp_path: Path):
    wav = tmp_path / "a.wav"
    _tone_wav(wav, 1.0)
    with pytest.raises(ValueError):
        plan_chunks(wav, 0)


def test_shift_words_keeps_words_inside_their_chunk():
    words = [
        {"word": "앞", "start": -0.5, "end": 0.5},  # starts before the chunk
        {"word": "중", "start": 1.0, "end": 2.0},
        {"word": "끝", "start": 4.5, "end": 6.0},  # runs past the chunk end
        {"word": "밖", "start": 6.0, "end": 7.0},  # wholly past it: dropped
    ]
    assert _shift_words(words, 10.0, 15.0) == [
        {"word": "앞", "start": 10.0, "end": 10.5},
        {"word": "중", "start": 11.0, "end": 12.0},
        {"word": "끝", "start": 14.5, "end": 15.0},
    ]


def test_plan_chunks_without_silence_still_respects_the_limit(tmp_path: Path):
    wav = tmp_path / "a.wav"
    _tone_wav(wav, 25.0)
    chunks = plan_chunks(wav, 10.0, search_s=4.0)
    assert all(b - a <= 10.0 for a, b in chunks)
    assert chunks[0][0] == 0.0 and chunks[-1][1] == 25.0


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
    monkeypatch.setattr(config, "GEMINI_ASR_MAX_CHUNK_SECONDS", 10.0)
    monkeypatch.setattr(config, "GEMINI_ASR_CUT_SEARCH_SECONDS", 4.0)
    wav = tmp_path / "audio.wav"
    _tone_wav(wav, 16.0, quiet=[(8.0, 8.4)])
    files = FakeFiles()
    responses = iter([_word_response("하나", 0.5, 1.0), _word_response("둘", 0.5, 1.0)])

    transcriber = GeminiTranscriber(
        client=SimpleNamespace(files=files),
        create_interaction=lambda body: next(responses),
    )
    result = transcriber.transcribe(wav, tmp_path)

    # 16 s under a 10 s limit → cut in the quiet gap at ~8.1 s; the second
    # chunk's times are shifted back onto the original timeline.
    assert result.words[0] == {"word": "하나", "start": 0.5, "end": 1.0}
    assert result.words[1]["word"] == "둘"
    assert result.words[1]["start"] == pytest.approx(8.6, abs=0.11)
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
    result = transcriber.transcribe(wav, tmp_path)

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
        transcriber.transcribe(wav, tmp_path)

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
