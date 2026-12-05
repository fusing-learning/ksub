"""Workdir: the on-disk state of one video's pipeline run.

Every stage reads its inputs from and writes its outputs into one folder. This
module owns what lives there: artifact names (current and legacy), which video
to read, whether a stage's output is already present, and the clean-up that
follows a successful write. Stages never test for files themselves.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ksub import config

# Internal pipeline artifacts (not for playback)
SOURCE_VIDEO = "source.mkv"
AUDIO_WAV = "audio.wav"
WORDS_JSON = "words.json"

# Legacy filenames from earlier versions
LEGACY_SUBTITLED = "subtitled.mkv"
LEGACY_SUBTITLED_MP4 = "subtitled.mp4"


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


@dataclass(frozen=True)
class Workdir:
    root: Path

    # --- names -------------------------------------------------------------

    @property
    def basename(self) -> str:
        """Base name shared by video + external SRTs (matches the folder name)."""
        return self.root.name or "video"

    @property
    def source_video(self) -> Path:
        """Downloaded video; deleted after mux unless --keep-source."""
        return self.root / SOURCE_VIDEO

    @property
    def audio(self) -> Path:
        """16 kHz mono WAV extracted from the video."""
        return self.root / AUDIO_WAV

    @property
    def words(self) -> Path:
        """ASR word timestamps."""
        return self.root / WORDS_JSON

    def srt(self, lang: str) -> Path:
        """Where a track is written: <basename>.<lang>.srt (VLC auto-loads it)."""
        config.get_lang(lang)
        return self.root / f"{self.basename}.{lang}.srt"

    def output_video(self, *, mp4: bool = False) -> Path:
        """Final muxed video: <basename>.mkv (or .mp4)."""
        return self.root / f"{self.basename}.{'mp4' if mp4 else 'mkv'}"

    def scratch(self, name: str) -> Path:
        """A temporary file the caller creates and removes."""
        return self.root / name

    # --- reading -----------------------------------------------------------

    def has(self, path: Path) -> bool:
        """True when path exists and is non-empty."""
        return _nonempty(path)

    def find_srt(self, lang: str) -> Path | None:
        """The track to read: <basename>.<lang>.srt, else legacy <lang>.srt."""
        for path in (self.srt(lang), self._legacy_srt(lang)):
            if _nonempty(path):
                return path
        return None

    def require_srt(self, lang: str) -> Path:
        """find_srt, or exit naming the file that should exist."""
        found = self.find_srt(lang)
        if found is None:
            print(f"error: expected {self.srt(lang)}", file=sys.stderr)
            raise SystemExit(1)
        return found

    def find_video(self) -> Path | None:
        """Video to read: source.mkv, else the muxed output, else legacy output.

        After mux deletes source.mkv, the muxed output carries the same video
        and audio streams, so it stands in for the source everywhere.
        """
        for path in (
            self.source_video,
            self.output_video(),
            self.output_video(mp4=True),
            self.root / LEGACY_SUBTITLED,
            self.root / LEGACY_SUBTITLED_MP4,
        ):
            if _nonempty(path):
                return path
        return None

    # --- stage state -------------------------------------------------------

    def downloaded(self) -> bool:
        """A video is here, plus audio.wav unless transcription no longer needs it."""
        if self.find_video() is None:
            return False
        return _nonempty(self.audio) or self.transcribed()

    def transcribed(self) -> bool:
        return _nonempty(self.words)

    def segmented(self) -> bool:
        return self.find_srt(config.SOURCE_LANG) is not None

    def translated(self, lang: str) -> bool:
        return _nonempty(self.srt(lang))

    def muxed(self, langs: list[str], *, mp4: bool = False) -> bool:
        """Output exists and no track it should carry has changed since."""
        output = self.output_video(mp4=mp4)
        if not _nonempty(output):
            return False
        built = output.stat().st_mtime
        for lang in (config.SOURCE_LANG, *langs):
            track = self.find_srt(lang)
            if track is not None and track.stat().st_mtime > built:
                return False
        return True

    # --- writing -----------------------------------------------------------

    def ensure_audio(self) -> Path:
        """audio.wav, extracting it from the video first if it is missing."""
        if not _nonempty(self.audio):
            if self.find_video() is None:
                print(
                    f"error: expected {self.audio} or a video file in {self.root}",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            self.extract_audio()
        return self.audio

    def extract_audio(self) -> Path:
        """(Re)write audio.wav from the current video."""
        video = self.find_video()
        if video is None:
            print(f"error: no video in {self.root} to extract audio from", file=sys.stderr)
            raise SystemExit(1)
        subprocess.run(
            [
                "ffmpeg", "-i", str(video),
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                str(self.audio), "-y",
            ],
            check=True,
            capture_output=True,
        )
        return self.audio

    def srt_written(self, lang: str) -> None:
        """Drop the legacy <lang>.srt now that the current name exists."""
        self._remove_if_superseded(self._legacy_srt(lang), self.srt(lang))

    def mux_written(self, *, video_in: Path, mp4: bool, keep_source: bool) -> None:
        """After a mux: delete source.mkv (unless kept) and legacy outputs."""
        output = self.output_video(mp4=mp4)
        if not keep_source and video_in == self.source_video and output != video_in:
            self.source_video.unlink(missing_ok=True)
        legacy_video = self.root / (LEGACY_SUBTITLED_MP4 if mp4 else LEGACY_SUBTITLED)
        self._remove_if_superseded(legacy_video, output)
        for lang in config.MUX_TRACK_ORDER:
            self.srt_written(lang)

    # --- internals ---------------------------------------------------------

    def _legacy_srt(self, lang: str) -> Path:
        return self.root / f"{config.get_lang(lang).cli}.srt"

    @staticmethod
    def _remove_if_superseded(legacy: Path, current: Path) -> None:
        if _nonempty(current) and legacy.is_file() and legacy != current:
            legacy.unlink()
