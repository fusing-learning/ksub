"""Helpers for the pipeline's audio.wav: 16 kHz mono PCM16, as Workdir writes it.

Standard library only, so cloud transcription needs no numpy. Reads seek to
the slice they need instead of loading the whole file (hours of audio are
hundreds of MB).
"""

from __future__ import annotations

import array
import sys
import wave
from pathlib import Path

SAMPLE_RATE = 16000


def _open(path: Path) -> wave.Wave_read:
    wav = wave.open(str(path), "rb")
    rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
    if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
        wav.close()
        raise ValueError(
            f"{path} must be 16 kHz mono PCM16 (got {rate} Hz, {channels} ch, {width * 8}-bit)"
        )
    return wav


def duration(path: Path) -> float:
    with _open(path) as wav:
        return wav.getnframes() / SAMPLE_RATE


def _read(wav: wave.Wave_read, start: float, end: float) -> bytes:
    first = max(0, int(start * SAMPLE_RATE))
    last = min(wav.getnframes(), int(end * SAMPLE_RATE))
    if last <= first:
        return b""
    wav.setpos(first)
    return wav.readframes(last - first)


def read_all(path: Path) -> bytes:
    """All of path's PCM16 frames (for VAD, which scores the whole file)."""
    with _open(path) as wav:
        return wav.readframes(wav.getnframes())


def _write(dest: Path, frames: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(frames)


def write_slice(src: Path, dest: Path, start: float, end: float) -> None:
    """Copy src's audio from start to end seconds into a new WAV at dest."""
    write_spans(src, dest, [(start, end)])


def write_spans(src: Path, dest: Path, spans: list[tuple[float, float]]) -> None:
    """Copy each (start, end) stretch of src, back to back, into a new WAV at dest."""
    with _open(src) as wav:
        frames = b"".join(_read(wav, start, end) for start, end in spans)
    _write(dest, frames)


def quietest_point(path: Path, lo: float, hi: float, *, window_s: float = 0.2) -> float:
    """Middle of the quietest window_s stretch between lo and hi seconds."""
    with _open(path) as wav:
        samples = array.array("h", _read(wav, lo, hi))
    if sys.byteorder == "big":
        samples.byteswap()

    step = max(1, int(window_s * SAMPLE_RATE))
    best_at, best_energy = hi, None
    for i in range(0, len(samples) - step + 1, step):
        energy = sum(x * x for x in samples[i : i + step])
        if best_energy is None or energy < best_energy:
            best_at, best_energy = lo + (i + step / 2) / SAMPLE_RATE, energy
    return best_at
