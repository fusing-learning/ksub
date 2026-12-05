"""Tests for the audio.wav helpers."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from ksub import audio


def _ramp_wav(path: Path, seconds: float, *, rate: int = 16000, channels: int = 1) -> None:
    """Sample n holds n % 30000, so a slice's first sample tells where it starts."""
    frames = bytearray()
    for n in range(int(seconds * rate)):
        frames += ((n % 30000).to_bytes(2, "little", signed=True)) * channels
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))


def test_write_slice_copies_just_that_stretch(tmp_path: Path):
    src, dest = tmp_path / "a.wav", tmp_path / "out" / "b.wav"
    _ramp_wav(src, 1.5)
    audio.write_slice(src, dest, 0.5, 1.0)
    with wave.open(str(dest), "rb") as wav:
        assert wav.getnframes() == 8000
        first = int.from_bytes(wav.readframes(1), "little", signed=True)
    assert first == 8000


def test_write_slice_clamps_to_the_file(tmp_path: Path):
    src, dest = tmp_path / "a.wav", tmp_path / "b.wav"
    _ramp_wav(src, 1.0)
    audio.write_slice(src, dest, 0.75, 5.0)
    assert audio.duration(dest) == 0.25


def test_rejects_other_formats(tmp_path: Path):
    stereo = tmp_path / "s.wav"
    _ramp_wav(stereo, 0.1, channels=2)
    with pytest.raises(ValueError, match="16 kHz mono PCM16"):
        audio.duration(stereo)


def test_write_slice_empty_when_start_not_before_end(tmp_path: Path):
    src, dest = tmp_path / "a.wav", tmp_path / "b.wav"
    _ramp_wav(src, 1.0)
    audio.write_slice(src, dest, 0.6, 0.6)
    assert audio.duration(dest) == 0.0
    audio.write_slice(src, dest, 0.8, 0.2)
    assert audio.duration(dest) == 0.0


def test_quietest_point_finds_the_silence(tmp_path: Path):
    path = tmp_path / "a.wav"
    rate = 16000
    frames = bytearray()
    for n in range(rate * 3):
        quiet = 1.6 <= n / rate < 1.8
        frames += (0 if quiet else (5000 if n % 2 else -5000)).to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    assert 1.6 < audio.quietest_point(path, 1.0, 3.0) < 1.8
