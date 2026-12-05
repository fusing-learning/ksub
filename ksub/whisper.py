"""Local Whisper transcribers: mlx-whisper (Apple Silicon) and whisper.cpp.

Both run Silero VAD first (unless built with vad=False): Whisper invents text
on music, applause and silence, so only detected speech reaches it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ksub import audio, config
from ksub.types import Transcript, Word
from ksub.vad import (
    SpeechSpan,
    collect_speech_spans,
    flatten_clip_timestamps,
    remap_concat_words,
    vad_deps_available,
)


def mlx_installed() -> bool:
    try:
        import mlx_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def whisper_cli_installed() -> bool:
    return shutil.which("whisper-cli") is not None


def speech_spans(wav: Path, *, vad: bool) -> list[SpeechSpan] | None:
    """VAD speech spans for Whisper, or None to transcribe the full file."""
    if not vad:
        return None
    if not vad_deps_available():
        print(
            "warning: VAD skipped — numpy/onnxruntime not installed "
            "(pip install 'ksub[vad]'); transcribing the full audio",
            file=sys.stderr,
        )
        return None

    spans = collect_speech_spans(wav)
    if not spans:
        print("warning: VAD found no speech — transcribing the full audio", file=sys.stderr)
        return None

    speech_s = sum(end - start for start, end in spans)
    print(f"VAD: {len(spans)} speech region(s), {speech_s:.1f}s kept")
    return spans


def adapt_mlx_segments(segments: list[dict]) -> list[Word]:
    """Flatten mlx-whisper segments into normalized words.json entries."""
    words: list[Word] = []
    for segment in segments:
        for entry in segment.get("words", []):
            word = entry.get("word", "")
            if word:
                word = word.lstrip()
            if not word or not word.strip():
                continue
            start = float(entry["start"])
            end = entry.get("end")
            if end is None:
                end = start + 0.01
            else:
                end = float(end)
            if start >= end:
                continue
            words.append({"word": word, "start": start, "end": end})
    words.sort(key=lambda w: w["start"])
    return words


def adapt_whisper_cpp_json(data: dict) -> list[Word]:
    """Convert whisper.cpp --output-json-full to words.json."""
    words: list[Word] = []
    for segment in data.get("transcription", []):
        entries = segment.get("words")
        if entries is None:
            entries = [
                t for t in segment.get("tokens", [])
                if not t.get("is_special", False)
            ]
        for entry in entries:
            word = entry.get("word") or entry.get("text", "")
            if word:
                word = word.lstrip()
            if not word or not word.strip():
                continue
            start = float(entry["t0"]) / 100.0
            end = float(entry["t1"]) / 100.0
            if start >= end:
                continue
            words.append({"word": word, "start": start, "end": end})
    words.sort(key=lambda w: w["start"])
    return words


class MlxWhisper:
    """Whisper large-v3 on Apple Silicon. Uses VAD spans as clip timestamps."""

    name = "mlx-whisper"

    def __init__(self, *, vad: bool = True):
        self.vad = vad

    def check(self) -> None:
        if not mlx_installed():
            print("error: mlx-whisper not installed — pip install 'ksub[mlx]'", file=sys.stderr)
            raise SystemExit(1)

    def transcribe(self, wav: Path, scratch_dir: Path) -> Transcript:
        spans = speech_spans(wav, vad=self.vad)
        import mlx.core as mx
        import mlx_whisper

        # Cap MLX's buffer reuse pool so freed memory is returned to the OS instead
        # of hoarded. Without this, RAM climbs into the high teens of GB on long
        # audio (large-v3 + word_timestamps) and stays pinned there for the run.
        mx.set_cache_limit(4 * 1024**3)

        print("Note: mlx-whisper may download ~3 GB model on first run (whisper-large-v3-mlx).")
        kwargs: dict = {
            "path_or_hf_repo": "mlx-community/whisper-large-v3-mlx",
            "language": "ko",
            "word_timestamps": True,
        }
        if spans:
            kwargs["clip_timestamps"] = flatten_clip_timestamps(spans)
            # Clips are non-contiguous (gaps are applause/BGM); don't feed previous
            # text across them or a loop in one window poisons the next.
            kwargs["condition_on_previous_text"] = False
        result = mlx_whisper.transcribe(str(wav), **kwargs)
        return Transcript(adapt_mlx_segments(result["segments"]))


def resolve_whisper_cpp_model() -> Path:
    """Resolve whisper.cpp model path."""
    env_path = os.environ.get("WHISPER_CPP_MODEL")
    if env_path:
        path = Path(os.path.expanduser(env_path))
        if path.is_file():
            return path

    path = Path(os.path.expanduser(config.WHISPER_CPP_MODEL))
    if path.is_file():
        return path

    print(
        "error: whisper.cpp model not found. Install with:\n"
        "  mkdir -p ~/.cache/whisper\n"
        "  curl -L -o ~/.cache/whisper/ggml-large-v3.bin \\\n"
        "    https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin\n"
        "  export WHISPER_CPP_MODEL=~/.cache/whisper/ggml-large-v3.bin",
        file=sys.stderr,
    )
    raise SystemExit(1)


class WhisperCpp:
    """whisper-cli. Transcribes the VAD spans concatenated, then maps times back."""

    name = "whisper.cpp"

    def __init__(self, *, vad: bool = True):
        self.vad = vad

    def check(self) -> None:
        if not whisper_cli_installed():
            print("error: whisper-cli not found — brew install whisper-cpp", file=sys.stderr)
            raise SystemExit(1)
        resolve_whisper_cpp_model()

    def transcribe(self, wav: Path, scratch_dir: Path) -> Transcript:
        spans = speech_spans(wav, vad=self.vad)
        model_path = resolve_whisper_cpp_model()
        asr_wav = wav
        speech_wav: Path | None = None
        if spans:
            speech_wav = scratch_dir / "audio_speech.wav"
            audio.write_spans(wav, speech_wav, spans)
            asr_wav = speech_wav

        output_prefix = scratch_dir / "transcript_raw"
        json_path = Path(f"{output_prefix}.json")
        try:
            subprocess.run(
                [
                    "whisper-cli",
                    "-m", str(model_path),
                    "-l", "ko",
                    "-f", str(asr_wav),
                    "--output-json-full",
                    "-ml", "1",
                    "-of", str(output_prefix),
                ],
                check=True,
                capture_output=True,
            )
            with open(json_path, encoding="utf-8") as f:
                words = adapt_whisper_cpp_json(json.load(f))
        finally:
            if speech_wav is not None:
                speech_wav.unlink(missing_ok=True)
            json_path.unlink(missing_ok=True)
        if spans:
            words = remap_concat_words(words, spans)
        return Transcript(words)
