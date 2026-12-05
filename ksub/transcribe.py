"""Stage: Transcribe audio to word-level timestamps.

Every engine sits behind the Transcriber interface: it takes the full audio and
returns words on that audio's timeline. Everything else is the engine's own
business: Whisper runs VAD first so music and silence never reach it (it
invents text there); Gemini takes all the audio, because it skips non-speech
itself and VAD drops speech that has background music under it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Protocol

from ksub.gemini_asr import GeminiTranscriber
from ksub.types import Transcript, write_words
from ksub.whisper import MlxWhisper, WhisperCpp, mlx_installed, whisper_cli_installed
from ksub.workdir import Workdir


class Transcriber(Protocol):
    name: str

    def check(self) -> None:
        """Exit with an actionable message if the engine can't run here."""

    def transcribe(self, wav: Path, scratch_dir: Path) -> Transcript:
        """Transcribe wav; scratch_dir is for temporary files the engine removes."""


def select_transcriber(asr: str, *, vad: bool = True) -> Transcriber:
    """'gemini' → cloud; 'local' → mlx-whisper if installed, else whisper.cpp.

    vad=False turns off Silero VAD before local Whisper; Gemini never uses it.
    """
    if asr == "gemini":
        if not vad:
            print(
                "warning: --no-vad only applies to --asr local; "
                "Gemini always transcribes the full audio",
                file=sys.stderr,
            )
        return GeminiTranscriber()
    if asr == "local":
        if mlx_installed():
            return MlxWhisper(vad=vad)
        if whisper_cli_installed():
            return WhisperCpp(vad=vad)
        print(
            "error: no ASR engine available — install mlx-whisper (pip install ksub[mlx]) "
            "or whisper-cpp (brew install whisper-cpp)",
            file=sys.stderr,
        )
        raise SystemExit(1)
    raise ValueError(f"unknown ASR engine: {asr}")


def run_transcribe(
    workdir: Workdir,
    *,
    vad: bool = True,
    asr: str = "gemini",
    transcriber: Transcriber | None = None,
) -> None:
    """Run the transcribe stage: audio.wav → words.json."""
    transcriber = transcriber or select_transcriber(asr, vad=vad)
    transcriber.check()
    wav = workdir.ensure_audio()

    result = transcriber.transcribe(wav, workdir.root)
    if result.cost_line:
        print(result.cost_line)
    write_words(workdir.words, result.words)
