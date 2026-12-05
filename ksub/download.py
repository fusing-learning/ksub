"""Stage: Download video and extract audio."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

from ksub import config
from ksub.workdir import Workdir


def check_prerequisites() -> None:
    """Verify yt-dlp and ffmpeg are available."""
    for cmd in ("yt-dlp", "ffmpeg"):
        try:
            subprocess.run(
                [cmd, "--version"] if cmd == "yt-dlp" else [cmd, "-version"],
                capture_output=True,
                check=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            print(f"error: {cmd} not found — install with: brew install {cmd}", file=sys.stderr)
            raise SystemExit(1)


def cookies_browser() -> str | None:
    """Browser to read YouTube cookies from; None disables cookies."""
    value = os.environ.get("KSUB_COOKIES_BROWSER", config.YTDLP_COOKIES_BROWSER).strip()
    if value.lower() in ("", "none", "off"):
        return None
    return value


_cookies_failed = False


# yt-dlp errors raised while *loading* browser cookies (not "sign in" prompts,
# which also mention cookies but won't be fixed by dropping them).
_COOKIE_LOAD_ERRORS = (
    "cookies database",
    "operation not permitted",
    "failed to decrypt",
    "could not copy",
    "unsupported browser",
)


def _looks_like_cookie_failure(stderr: str) -> bool:
    text = stderr.lower()
    return any(marker in text for marker in _COOKIE_LOAD_ERRORS)


def run_ytdlp(args: list[str]) -> subprocess.CompletedProcess:
    """Run yt-dlp with browser cookies, retrying without them if cookies can't be read."""
    global _cookies_failed
    base = ["yt-dlp", "--remote-components", "ejs:github", *args]
    browser = None if _cookies_failed else cookies_browser()
    if browser is None:
        return subprocess.run(base, capture_output=True, text=True)

    result = subprocess.run(
        [*base, "--cookies-from-browser", browser],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 and _looks_like_cookie_failure(result.stderr):
        _cookies_failed = True
        print(
            f"warning: couldn't read {browser} cookies; retrying without them "
            "(set KSUB_COOKIES_BROWSER=firefox/safari/none to change)",
            file=sys.stderr,
        )
        return subprocess.run(base, capture_output=True, text=True)
    return result


def fetch_title(url: str) -> str:
    """Fetch video title via yt-dlp."""
    result = run_ytdlp(["--print", "title", url])
    if result.returncode != 0:
        print(f"error: failed to fetch title: {result.stderr}", file=sys.stderr)
        raise SystemExit(1)
    return result.stdout.strip()


def sanitize_title(title: str, url: str | None = None) -> str:
    """Sanitize a video title for use as a directory / output basename."""
    cleaned = re.sub(r"[^\w\s\-가-힣一-鿿々〆〤]", "", title, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.replace(" ", "_")
    if len(cleaned) > 60:
        cleaned = cleaned[:60]
    if not cleaned:
        if url:
            url_hash = hashlib.sha256(url.encode()).hexdigest()[:8]
            cleaned = f"video_{url_hash}"
        else:
            cleaned = "video_unknown"
    return cleaned


def download_video(url: str, mkv_path: Path) -> None:
    """Download video with two-format fallback."""
    primary = [
        "-f",
        "bestvideo+bestaudio/best",
        "--merge-output-format",
        "mkv",
        "-o",
        str(mkv_path),
        url,
    ]
    result = run_ytdlp(primary)
    if result.returncode == 0:
        return

    fallback = [
        "-f",
        "best",
        "--merge-output-format",
        "mkv",
        "-o",
        str(mkv_path),
        url,
    ]
    result = run_ytdlp(fallback)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        print(
            "Download failed. Video may be DRM-protected, private, or live — not supported in v1.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def run_download(workdir: Workdir, url: str, *, redownload: bool = False) -> None:
    """Run the download stage: source.mkv + audio.wav.

    Downloads only when the workdir has no video yet (or redownload is set);
    after mux, the muxed output stands in for the deleted source.mkv.
    """
    check_prerequisites()
    workdir.root.mkdir(parents=True, exist_ok=True)

    if redownload or workdir.find_video() is None:
        download_video(url, workdir.source_video)
        workdir.extract_audio()
        return

    workdir.ensure_audio()
