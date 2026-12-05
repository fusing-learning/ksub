"""Tests for the transcribe stage, its Transcriber seam, and the local Whisper adapters."""

from __future__ import annotations

import json
import sys
import types
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from ksub import transcribe
from ksub.types import Transcript, WordValidationError, normalize_words, validate_words
from ksub.whisper import (
    MlxWhisper,
    WhisperCpp,
    adapt_mlx_segments,
    adapt_whisper_cpp_json,
    speech_spans,
)
from ksub.workdir import Workdir


FIXTURES = Path(__file__).parent / "fixtures"


def test_normalize_words_coerces_string_timestamps():
    words = [{"word": "안녕", "start": "0.5", "end": "1.5"}]
    normalize_words(words)
    validate_words(words)
    assert words[0]["start"] == 0.5
    assert words[0]["end"] == 1.5
    assert isinstance(words[0]["start"], float)
    assert isinstance(words[0]["end"], float)


def test_validate_words_rejects_missing_word_text():
    with pytest.raises(WordValidationError):
        validate_words([{"start": 0.0, "end": 1.0}])


def test_validate_words_rejects_empty_word_text():
    with pytest.raises(WordValidationError):
        validate_words([{"word": "  ", "start": 0.0, "end": 1.0}])


def test_validate_words_rejects_non_numeric_timestamp():
    with pytest.raises(WordValidationError):
        normalize_words([{"word": "안녕", "start": "abc", "end": 1.0}])


def test_validate_words_rejects_non_positive_duration():
    with pytest.raises(WordValidationError):
        validate_words([{"word": "안녕", "start": 1.0, "end": 1.0}])


def test_whisper_cpp_adapter():
    with open(FIXTURES / "whisper_cpp_sample.json", encoding="utf-8") as f:
        data = json.load(f)

    words = adapt_whisper_cpp_json(data)
    validate_words(words)

    assert len(words) == 3
    assert words[0] == {"word": "안녕하세요", "start": 0.0, "end": 1.2}
    assert words[1] == {"word": "여러분", "start": 1.3, "end": 2.5}
    assert words[2] == {"word": "반갑습니다", "start": 3.0, "end": 5.0}


def test_mlx_adapter_normalization():
    with open(FIXTURES / "mlx_sample.json", encoding="utf-8") as f:
        data = json.load(f)

    words = adapt_mlx_segments(data["segments"])
    validate_words(words)

    assert words == [
        {"word": "안녕하세요", "start": 0.0, "end": 1.2},
        {"word": "여러분", "start": 1.3, "end": 2.5},
        {"word": "missing_end", "start": 4.0, "end": 4.01},
    ]


def test_adapters_produce_same_schema():
    with open(FIXTURES / "whisper_cpp_sample.json", encoding="utf-8") as f:
        cpp_data = json.load(f)
    with open(FIXTURES / "mlx_sample.json", encoding="utf-8") as f:
        mlx_data = json.load(f)

    cpp_words = adapt_whisper_cpp_json(cpp_data)
    mlx_words = adapt_mlx_segments(mlx_data["segments"])

    for words in (cpp_words, mlx_words):
        assert isinstance(words, list)
        for entry in words:
            assert set(entry.keys()) == {"word", "start", "end"}
            assert isinstance(entry["word"], str) and entry["word"]
            assert isinstance(entry["start"], float)
            assert isinstance(entry["end"], float)
            assert entry["start"] < entry["end"]


class FakeTranscriber:
    """Records what the stage hands it and returns fixed words."""

    name = "fake"

    def __init__(self, words, cost_line=None, check_error=None):
        self.words = words
        self.cost_line = cost_line
        self.check_error = check_error
        self.calls: list[tuple] = []

    def check(self):
        if self.check_error:
            raise self.check_error

    def transcribe(self, wav, scratch_dir):
        self.calls.append((wav, scratch_dir))
        return Transcript([dict(w) for w in self.words], self.cost_line)


@pytest.fixture
def wd(tmp_path: Path) -> Workdir:
    (tmp_path / "audio.wav").write_bytes(b"\x00" * 64)
    return Workdir(tmp_path)


def test_audio_reaches_the_transcriber_and_words_are_written(wd: Workdir, capsys):
    fake = FakeTranscriber([{"word": "안녕", "start": 1.0, "end": 1.5}], cost_line="Transcription: $0.01")
    transcribe.run_transcribe(wd, transcriber=fake)

    assert fake.calls == [(wd.audio, wd.root)]
    assert json.loads(wd.words.read_text(encoding="utf-8")) == fake.words
    assert "Transcription: $0.01" in capsys.readouterr().out


def test_engine_checked_before_audio_is_touched(tmp_path: Path):
    empty = Workdir(tmp_path)  # no audio, no video
    fake = FakeTranscriber([], check_error=SystemExit(1))
    with patch("ksub.workdir.subprocess.run") as ffmpeg:
        with pytest.raises(SystemExit):
            transcribe.run_transcribe(empty, transcriber=fake)
    ffmpeg.assert_not_called()
    assert fake.calls == []


def test_hallucinations_are_dropped_before_words_json(wd: Workdir, capsys):
    loop = "like" * 20
    fake = FakeTranscriber([
        {"word": "안녕", "start": 0.0, "end": 0.5},
        {"word": loop, "start": 1.0, "end": 2.0},
    ])
    transcribe.run_transcribe(wd, transcriber=fake)
    assert [w["word"] for w in json.loads(wd.words.read_text(encoding="utf-8"))] == ["안녕"]
    assert "removed repetitive hallucination" in capsys.readouterr().err


def test_invalid_words_exit_without_writing(wd: Workdir, capsys):
    fake = FakeTranscriber([])
    with pytest.raises(SystemExit):
        transcribe.run_transcribe(wd, transcriber=fake)
    assert not wd.words.exists()
    assert "no entries" in capsys.readouterr().err


def test_select_transcriber(capsys):
    assert transcribe.select_transcriber("gemini").name == "gemini"
    with patch("ksub.transcribe.mlx_installed", return_value=True):
        mlx = transcribe.select_transcriber("local", vad=False)
        assert mlx.name == "mlx-whisper" and mlx.vad is False
    with patch("ksub.transcribe.mlx_installed", return_value=False):
        with patch("ksub.transcribe.whisper_cli_installed", return_value=True):
            cpp = transcribe.select_transcriber("local")
            assert cpp.name == "whisper.cpp" and cpp.vad is True
        with patch("ksub.transcribe.whisper_cli_installed", return_value=False):
            with pytest.raises(SystemExit):
                transcribe.select_transcriber("local")
    assert "--no-vad" not in capsys.readouterr().err


def test_no_vad_with_gemini_warns_it_has_no_effect(capsys):
    assert transcribe.select_transcriber("gemini", vad=False).name == "gemini"
    assert "--no-vad only applies to --asr local" in capsys.readouterr().err


@pytest.fixture
def vad_installed():
    with patch("ksub.whisper.vad_deps_available", return_value=True):
        yield


def test_speech_spans_from_vad(tmp_path: Path, vad_installed, capsys):
    with patch("ksub.whisper.collect_speech_spans", return_value=[(1.0, 2.0)]):
        assert speech_spans(tmp_path / "a.wav", vad=True) == [(1.0, 2.0)]
    assert "VAD: 1 speech region(s)" in capsys.readouterr().out


def test_speech_spans_off(tmp_path: Path, vad_installed):
    with patch("ksub.whisper.collect_speech_spans") as collect:
        assert speech_spans(tmp_path / "a.wav", vad=False) is None
    collect.assert_not_called()


def test_speech_spans_empty_vad_falls_back_to_full_audio(tmp_path: Path, vad_installed, capsys):
    with patch("ksub.whisper.collect_speech_spans", return_value=[]):
        assert speech_spans(tmp_path / "a.wav", vad=True) is None
    assert "VAD found no speech" in capsys.readouterr().err


def test_speech_spans_missing_deps_falls_back(tmp_path: Path, capsys):
    with patch("ksub.whisper.vad_deps_available", return_value=False):
        with patch("ksub.whisper.collect_speech_spans") as collect:
            assert speech_spans(tmp_path / "a.wav", vad=True) is None
    collect.assert_not_called()
    assert "VAD skipped" in capsys.readouterr().err


def test_mlx_adapter_turns_spans_into_clip_timestamps(tmp_path: Path, monkeypatch):
    seen: dict = {}
    fake_mlx_whisper = types.SimpleNamespace(
        transcribe=lambda path, **kw: seen.update(kw) or {"segments": []}
    )
    fake_core = types.SimpleNamespace(set_cache_limit=lambda n: None)
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx_whisper)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_core))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    with patch("ksub.whisper.vad_deps_available", return_value=True):
        with patch("ksub.whisper.collect_speech_spans", return_value=[(1.0, 2.0), (4.0, 5.0)]):
            MlxWhisper().transcribe(tmp_path / "a.wav", tmp_path)
    assert seen["clip_timestamps"] == [1.0, 2.0, 4.0, 5.0]
    assert seen["condition_on_previous_text"] is False

    seen.clear()
    MlxWhisper(vad=False).transcribe(tmp_path / "a.wav", tmp_path)
    assert "clip_timestamps" not in seen


def _silence_wav(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(seconds * 16000))


def test_whisper_cpp_adapter_maps_concatenated_speech_back(tmp_path: Path):
    wav = tmp_path / "audio.wav"
    _silence_wav(wav, 30.0)
    spans = [(10.0, 12.0), (20.0, 22.0)]

    def fake_cli(cmd, **kwargs):
        # whisper-cli sees 4 s of concatenated speech; a word at 2.5 s lies in span 2.
        assert Path(cmd[cmd.index("-f") + 1]).name == "audio_speech.wav"
        out = Path(cmd[cmd.index("-of") + 1] + ".json")
        out.write_text(json.dumps({"transcription": [
            {"words": [{"word": "안녕", "t0": 250, "t1": 300}]}
        ]}), encoding="utf-8")

    with patch("ksub.whisper.resolve_whisper_cpp_model", return_value=tmp_path / "m.bin"):
        with patch("ksub.whisper.subprocess.run", side_effect=fake_cli):
            with patch("ksub.whisper.speech_spans", return_value=spans):
                result = WhisperCpp().transcribe(wav, tmp_path)

    assert result.words == [{"word": "안녕", "start": 20.5, "end": 21.0}]
    assert not (tmp_path / "audio_speech.wav").exists()
    assert not (tmp_path / "transcript_raw.json").exists()
