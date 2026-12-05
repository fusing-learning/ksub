"""Tests for CLI stage orchestration and workdir resolution."""

from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest

from ksub import cli
from ksub.workdir import Workdir

URL = "https://example.test/watch"
STAGES = {
    "download": "ksub.cli.download.run_download",
    "transcribe": "ksub.cli.transcribe.run_transcribe",
    "segment": "ksub.cli.segment.run_segment",
    "translate": "ksub.cli.translate.run_translate",
    "mux": "ksub.cli.mux.run_mux",
}


def _touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _run(argv: list[str], *, effects: dict | None = None):
    """Run the CLI with every stage's work patched out; return (mocks, events, summary)."""
    effects = effects or {}
    events: list[str] = []
    mocks = {}
    with ExitStack() as stack:
        for name, target in STAGES.items():
            def record(*args, _name=name, **kwargs):
                events.append(_name)
                effect = effects.get(_name)
                return effect(*args, **kwargs) if effect else None

            mocks[name] = stack.enter_context(patch(target, side_effect=record))
        mocks["fetch_title"] = stack.enter_context(
            patch("ksub.cli.download.fetch_title", return_value="Episode Title")
        )
        summary = stack.enter_context(patch("ksub.cli._print_summary"))
        cli.main(argv)
    return mocks, events, summary


def _finished_workdir(root: Path, langs: tuple[str, ...] = ("zh",)) -> Workdir:
    """A workdir after a full run: mux has deleted source.mkv."""
    wd = Workdir(root)
    for path in (wd.audio, wd.words, wd.srt("ko"), *(wd.srt(lang) for lang in langs)):
        _touch(path)
    old = wd.audio.stat().st_mtime - 60
    for path in root.iterdir():
        os.utime(path, (old, old))
    _touch(wd.output_video())
    return wd


def test_print_summary_labels_actual_srt_filenames(tmp_path: Path, capsys):
    wd = Workdir(tmp_path / "Episode_Title")
    _touch(wd.srt("ko"))
    _touch(wd.srt("en"))

    cli._print_summary(wd)

    out = capsys.readouterr().out
    assert "Episode_Title.ko.srt:" in out
    assert "Episode_Title.en.srt:" in out
    assert "\n  ko.srt:" not in out


def test_full_pipeline_runs_stages_in_order(tmp_path: Path):
    out_dir = tmp_path / "out"
    wd = Workdir((out_dir / "Episode_Title").resolve())

    mocks, events, summary = _run(
        [URL, "--out", str(out_dir), "--langs", "zh,en"],
        effects={"translate": lambda *a, **k: "cost line"},
    )

    mocks["fetch_title"].assert_called_once_with(URL)
    assert events == ["download", "transcribe", "segment", "translate", "mux"]
    mocks["download"].assert_called_once_with(wd, URL, redownload=False)
    mocks["transcribe"].assert_called_once_with(wd, vad=True, asr="gemini")
    mocks["segment"].assert_called_once_with(wd)
    mocks["translate"].assert_called_once_with(wd, ["zh", "en"], engine=None)
    mocks["mux"].assert_called_once_with(wd, ["zh", "en"], mp4=False, keep_source=False)
    summary.assert_called_once_with(wd, muxed_path=wd.output_video(), cost_line="cost line")


def test_rerun_of_finished_workdir_does_nothing(tmp_path: Path):
    # Regression: after mux deleted source.mkv, a re-run used to download the video again.
    wd = _finished_workdir(tmp_path / "episode")

    _, events, _ = _run([URL, "--workdir", str(wd.root), "--langs", "zh"])

    assert events == []


def test_skip_download_after_mux_uses_muxed_video(tmp_path: Path):
    # Regression: --skip-download used to exit because source.mkv was gone.
    wd = _finished_workdir(tmp_path / "episode")
    wd.words.unlink()

    _, events, _ = _run(["--skip-download", "--workdir", str(wd.root), "--langs", "zh"])

    assert events == ["transcribe"]


def test_adding_a_language_translates_it_and_remuxes(tmp_path: Path):
    wd = _finished_workdir(tmp_path / "episode")

    mocks, events, _ = _run(
        ["--workdir", str(wd.root), "--langs", "zh,en"],
        effects={"translate": lambda workdir, langs, **k: _touch(workdir.srt("en"))},
    )

    assert events == ["translate", "mux"]
    mocks["translate"].assert_called_once_with(wd, ["en"], engine=None)


def test_edited_srt_triggers_remux(tmp_path: Path):
    wd = _finished_workdir(tmp_path / "episode")
    os.utime(wd.srt("zh"), None)

    _, events, _ = _run(["--workdir", str(wd.root), "--langs", "zh"])

    assert events == ["mux"]


def test_force_reruns_everything(tmp_path: Path):
    wd = _finished_workdir(tmp_path / "episode")

    mocks, events, _ = _run([URL, "--workdir", str(wd.root), "--langs", "zh", "--force"])

    assert events == ["download", "transcribe", "segment", "translate", "mux"]
    mocks["download"].assert_called_once_with(wd, URL, redownload=True)


def test_download_without_url_explains(tmp_path: Path, capsys):
    with pytest.raises(SystemExit):
        _run(["--workdir", str(tmp_path / "episode")])
    assert "YouTube URL required" in capsys.readouterr().err


def test_translate_only_uses_workdir_without_url(tmp_path: Path):
    wd = Workdir((tmp_path / "episode").resolve())

    mocks, events, summary = _run(
        [
            "--translate-only", "--workdir", str(wd.root), "--langs", "en",
            "--force", "--engine-translate", "ollama",
        ],
        effects={"translate": lambda *a, **k: "cost line"},
    )

    mocks["fetch_title"].assert_not_called()
    assert events == ["translate"]
    mocks["translate"].assert_called_once_with(wd, ["en"], engine="ollama")
    summary.assert_called_once_with(wd, muxed_path=None, cost_line="cost line")


def test_mux_only_requires_workdir(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--mux-only"])

    assert exc_info.value.code == 1
    assert "--mux-only requires --workdir" in capsys.readouterr().err


def test_no_vad_and_asr_reach_transcribe(tmp_path: Path):
    wd = Workdir((tmp_path / "episode").resolve())

    mocks, _, _ = _run(
        ["--transcribe-only", "--workdir", str(wd.root), "--no-vad", "--asr", "local"]
    )

    mocks["transcribe"].assert_called_once_with(wd, vad=False, asr="local")
