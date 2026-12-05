"""Tests for the Workdir: artifact names, stage state, and clean-up."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from ksub.workdir import Workdir


def _touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def wd(tmp_path: Path) -> Workdir:
    root = tmp_path / "episode"
    root.mkdir()
    return Workdir(root)


def test_names_follow_folder(wd: Workdir):
    assert wd.srt("zh") == wd.root / "episode.zh.srt"
    assert wd.output_video() == wd.root / "episode.mkv"
    assert wd.output_video(mp4=True) == wd.root / "episode.mp4"


def test_unsupported_language_raises(wd: Workdir):
    with pytest.raises(ValueError, match="unsupported language: fr"):
        wd.srt("fr")


def test_find_srt_falls_back_to_legacy_name(wd: Workdir):
    _touch(wd.root / "zh.srt")
    assert wd.find_srt("zh") == wd.root / "zh.srt"
    _touch(wd.root / "episode.zh.srt")
    assert wd.find_srt("zh") == wd.root / "episode.zh.srt"


def test_empty_files_do_not_count(wd: Workdir):
    _touch(wd.words, "")
    _touch(wd.srt("ko"), "")
    assert not wd.transcribed()
    assert not wd.segmented()


def test_downloaded_after_mux_deleted_the_source(wd: Workdir):
    # A finished run: mux deleted source.mkv, the muxed output carries the video.
    _touch(wd.output_video())
    _touch(wd.audio)
    assert wd.find_video() == wd.output_video()
    assert wd.downloaded()


def test_not_downloaded_without_audio(wd: Workdir):
    _touch(wd.source_video)
    assert not wd.downloaded()


def test_ensure_audio_extracts_from_whatever_video_exists(wd: Workdir):
    _touch(wd.output_video())
    with patch("ksub.workdir.subprocess.run") as run:
        assert wd.ensure_audio() == wd.audio
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-i") + 1] == str(wd.output_video())


def test_ensure_audio_keeps_existing_audio(wd: Workdir):
    _touch(wd.audio)
    with patch("ksub.workdir.subprocess.run") as run:
        wd.ensure_audio()
    run.assert_not_called()


def test_ensure_audio_without_video_exits(wd: Workdir, capsys):
    with pytest.raises(SystemExit):
        wd.ensure_audio()
    assert "or a video file in" in capsys.readouterr().err


def test_muxed_is_stale_when_a_track_changed_after_mux(wd: Workdir):
    _touch(wd.srt("ko"))
    _touch(wd.srt("en"))
    _touch(wd.output_video())
    old = wd.output_video().stat().st_mtime - 10
    for path in (wd.srt("ko"), wd.srt("en")):
        os.utime(path, (old, old))
    assert wd.muxed(["en"])

    os.utime(wd.srt("en"), None)  # edited (or newly translated) after the mux
    assert not wd.muxed(["en"])
    assert wd.muxed([])  # a track not asked for doesn't matter


def test_srt_written_removes_legacy_name(wd: Workdir):
    _touch(wd.srt("ko"))
    _touch(wd.root / "ko.srt")
    _touch(wd.root / "en.srt")
    wd.srt_written("ko")
    assert not (wd.root / "ko.srt").exists()
    assert (wd.root / "en.srt").is_file()


def test_srt_written_keeps_legacy_when_current_is_empty(wd: Workdir):
    _touch(wd.srt("ko"), "")
    _touch(wd.root / "ko.srt")
    wd.srt_written("ko")
    assert (wd.root / "ko.srt").is_file()


def test_mux_written_deletes_source_and_legacy_outputs(wd: Workdir):
    _touch(wd.source_video)
    _touch(wd.output_video())
    _touch(wd.root / "subtitled.mkv")
    _touch(wd.root / "subtitled.mp4")
    wd.mux_written(video_in=wd.source_video, mp4=False, keep_source=False)
    assert not wd.source_video.exists()
    assert not (wd.root / "subtitled.mkv").exists()
    assert (wd.root / "subtitled.mp4").is_file()  # other format untouched


def test_mux_written_keep_source(wd: Workdir):
    _touch(wd.source_video)
    _touch(wd.output_video())
    wd.mux_written(video_in=wd.source_video, mp4=False, keep_source=True)
    assert wd.source_video.is_file()


def test_downloaded_without_audio_once_transcribed(wd: Workdir):
    # audio.wav is only an input to transcription; after that the video suffices.
    _touch(wd.output_video())
    _touch(wd.words)
    assert wd.downloaded()
