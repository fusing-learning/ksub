"""Tests for the Gemini cloud ASR engine (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ksub import transcribe
from ksub.gemini_asr import adapt_gemini_interaction, chunk_spans, parse_offset
from ksub.types import validate_words


@pytest.fixture(autouse=True)
def _vad_deps_present():
    with patch("ksub.transcribe.vad_deps_available", return_value=True):
        yield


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


def test_run_transcribe_gemini_skips_local_engines(tmp_path: Path, capsys):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"\x00" * 64)

    words = [{"word": "안녕", "start": 1.0, "end": 1.5}]
    spans = [(1.0, 2.0)]
    usage = SimpleNamespace(input_tokens=100, output_tokens=50, cost_usd=lambda: 0.001)
    with patch("ksub.transcribe.collect_speech_spans", return_value=spans):
        with patch("ksub.transcribe.check_gemini_asr_prerequisites"):
            with patch("ksub.transcribe.check_prerequisites") as local_check:
                with patch(
                    "ksub.transcribe.transcribe_gemini", return_value=(words, usage)
                ) as gemini:
                    transcribe.run_transcribe(tmp_path, force=True, vad=True, asr="gemini")

    local_check.assert_not_called()
    gemini.assert_called_once_with(wav, tmp_path, speech_spans=spans)
    assert json.loads((tmp_path / "words.json").read_text(encoding="utf-8")) == words
    assert "est. $0.00" in capsys.readouterr().out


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
