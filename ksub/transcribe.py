"""Stage: Transcribe audio to word-level timestamps.

Every engine sits behind the Transcriber interface: it takes the full audio
plus the VAD speech spans (or None for the whole file) and returns words on the
original timeline. How an engine uses the spans (clip timestamps, concatenated
audio, chunked uploads) and which scratch files it needs is its own business.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Protocol

from ksub.gemini_asr import GeminiTranscriber
from ksub.types import Transcript, write_words
from ksub.vad import SpeechSpan, collect_speech_spans, vad_deps_available
from ksub.whisper import MlxWhisper, WhisperCpp, mlx_installed, whisper_cli_installed
from ksub.workdir import Workdir


class Transcriber(Protocol):
    name: str

    def check(self) -> None:
        """Exit with an actionable message if the engine can't run here."""

    def transcribe(
        self, wav: Path, spans: list[SpeechSpan] | None, scratch_dir: Path
    ) -> Transcript:
        """Transcribe wav. spans limits work to speech; times stay on wav's timeline."""


def select_transcriber(asr: str) -> Transcriber:
    """'gemini' → cloud; 'local' → mlx-whisper if installed, else whisper.cpp."""
    if asr == "gemini":
        return GeminiTranscriber()
    if asr == "local":
        if mlx_installed():
            return MlxWhisper()
        if whisper_cli_installed():
            return WhisperCpp()
        print(
            "error: no ASR engine available — install mlx-whisper (pip install ksub[mlx]) "
            "or whisper-cpp (brew install whisper-cpp)",
            file=sys.stderr,
        )
        raise SystemExit(1)
    raise ValueError(f"unknown ASR engine: {asr}")


def _resolve_speech_spans(wav_path: Path, *, vad: bool) -> list[SpeechSpan] | None:
    """Return VAD speech spans, or None to transcribe the full file."""
    if not vad:
        return None
    if not vad_deps_available():
        print(
            "warning: VAD skipped — numpy/onnxruntime not installed "
            "(pip install 'ksub[vad]'); transcribing the full audio",
            file=sys.stderr,
        )
        return None

    spans = collect_speech_spans(wav_path)
    if not spans:
        print(
            "warning: VAD found no speech — transcribing the full audio",
            file=sys.stderr,
        )
        return None

    speech_s = sum(end - start for start, end in spans)
    print(f"VAD: {len(spans)} speech region(s), {speech_s:.1f}s kept")
    return spans


def run_transcribe(
    workdir: Workdir,
    *,
    vad: bool = True,
    asr: str = "gemini",
    transcriber: Transcriber | None = None,
) -> None:
    """Run the transcribe stage: audio.wav → words.json."""
    transcriber = transcriber or select_transcriber(asr)
    transcriber.check()
    wav = workdir.ensure_audio()
    spans = _resolve_speech_spans(wav, vad=vad)

    result = transcriber.transcribe(wav, spans, workdir.root)
    if result.cost_line:
        print(result.cost_line)
    write_words(workdir.words, result.words)
