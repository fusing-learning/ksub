"""Tests for yt-dlp cookie handling."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from ksub import download


@pytest.fixture(autouse=True)
def _reset_cookie_state(monkeypatch):
    monkeypatch.setattr(download, "_cookies_failed", False)
    monkeypatch.delenv("KSUB_COOKIES_BROWSER", raising=False)


def _proc(returncode: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout="title\n", stderr=stderr)


def test_uses_chrome_cookies_by_default():
    with patch("ksub.download.subprocess.run", return_value=_proc(0)) as run:
        download.run_ytdlp(["--print", "title", "URL"])
    cmd = run.call_args.args[0]
    assert cmd[0] == "yt-dlp"
    assert cmd[-2:] == ["--cookies-from-browser", "chrome"]


def test_retries_without_cookies_when_cookie_db_unreadable(capsys):
    failures = [
        _proc(1, 'ERROR: could not find chrome cookies database in "/Users/x/Chrome"'),
        _proc(0),
        _proc(0),
    ]
    with patch("ksub.download.subprocess.run", side_effect=failures) as run:
        result = download.run_ytdlp(["--print", "title", "URL"])
        download.run_ytdlp(["-f", "best", "URL"])

    assert result.returncode == 0
    retry_cmd = run.call_args_list[1].args[0]
    assert "--cookies-from-browser" not in retry_cmd
    # Later calls in the same run skip cookies instead of failing again.
    assert "--cookies-from-browser" not in run.call_args_list[2].args[0]
    assert "couldn't read chrome cookies" in capsys.readouterr().err


def test_other_failures_do_not_retry():
    with patch(
        "ksub.download.subprocess.run",
        return_value=_proc(1, "ERROR: Sign in to confirm you're not a bot. Use --cookies-from-browser"),
    ) as run:
        result = download.run_ytdlp(["--print", "title", "URL"])
    assert result.returncode == 1
    assert run.call_count == 1


@pytest.mark.parametrize("value", ["none", "", "off"])
def test_env_can_disable_cookies(monkeypatch, value):
    monkeypatch.setenv("KSUB_COOKIES_BROWSER", value)
    with patch("ksub.download.subprocess.run", return_value=_proc(0)) as run:
        download.run_ytdlp(["URL"])
    assert "--cookies-from-browser" not in run.call_args.args[0]


def test_env_selects_browser(monkeypatch):
    monkeypatch.setenv("KSUB_COOKIES_BROWSER", "firefox")
    with patch("ksub.download.subprocess.run", return_value=_proc(0)) as run:
        download.run_ytdlp(["URL"])
    assert run.call_args.args[0][-2:] == ["--cookies-from-browser", "firefox"]


def _workdir_with(tmp_path, *names):
    from ksub.workdir import Workdir

    wd = Workdir(tmp_path / "episode")
    wd.root.mkdir()
    for name in names:
        (wd.root / name).write_text("x", encoding="utf-8")
    return wd


def test_run_download_reuses_muxed_video(tmp_path):
    wd = _workdir_with(tmp_path, "episode.mkv")
    with patch("ksub.download.check_prerequisites"):
        with patch("ksub.download.download_video") as fetch:
            with patch("ksub.workdir.subprocess.run") as ffmpeg:
                download.run_download(wd, "URL")
    fetch.assert_not_called()
    assert ffmpeg.call_count == 1  # audio.wav extracted from episode.mkv


def test_run_download_fetches_when_no_video(tmp_path):
    wd = _workdir_with(tmp_path)

    def fake_fetch(url, path):
        path.write_text("video", encoding="utf-8")

    with patch("ksub.download.check_prerequisites"):
        with patch("ksub.download.download_video", side_effect=fake_fetch) as fetch:
            with patch("ksub.workdir.subprocess.run"):
                download.run_download(wd, "URL")
    fetch.assert_called_once_with("URL", wd.source_video)


def test_run_download_redownload_replaces_audio(tmp_path):
    wd = _workdir_with(tmp_path, "source.mkv", "audio.wav")
    with patch("ksub.download.check_prerequisites"):
        with patch("ksub.download.download_video") as fetch:
            with patch("ksub.workdir.subprocess.run") as ffmpeg:
                download.run_download(wd, "URL", redownload=True)
    fetch.assert_called_once()
    assert ffmpeg.call_count == 1
