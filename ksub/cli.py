"""CLI entry point and stage orchestration."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ksub import config, download, mux, segment, transcribe, translate
from ksub.workdir import Workdir


@dataclass
class RunContext:
    args: argparse.Namespace
    workdir: Workdir
    langs: list[str]

    @property
    def force(self) -> bool:
        return self.args.force


@dataclass
class RunResult:
    muxed_path: Path | None = None
    cost_line: str | None = None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YouTube → multilingual subtitled video pipeline (Korean source)",
    )
    parser.add_argument("url", nargs="?", help="YouTube URL (optional for workdir-only stages)")
    parser.add_argument("--out", default=".", help="Output directory (default: current directory)")
    parser.add_argument(
        "--langs",
        default="zh",
        metavar="LANGS",
        help='Comma-separated: zh, en, or en,zh. Use "" for no translation.',
    )
    parser.add_argument("--force", action="store_true", help="Re-run stages even if outputs exist")
    parser.add_argument("--mp4", action="store_true", help="Output MP4 instead of MKV")
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Keep source.mkv after mux (default: delete to save disk space)",
    )
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--transcribe-only", action="store_true")
    parser.add_argument("--segment-only", action="store_true")
    parser.add_argument("--no-mux", action="store_true")
    parser.add_argument("--translate-only", action="store_true")
    parser.add_argument("--mux-only", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--workdir", help="Explicit work directory path")
    parser.add_argument(
        "--engine-translate",
        choices=["gemini", "ollama"],
        help="Translation engine (overrides config)",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Skip Silero VAD; transcribe the full audio including non-speech",
    )
    parser.add_argument(
        "--asr",
        choices=["local", "gemini"],
        default="gemini",
        help="Speech recognition: Gemini cloud transcription (default) or local Whisper",
    )

    args = parser.parse_args(argv)

    stage_flags = [
        args.download_only,
        args.transcribe_only,
        args.segment_only,
        args.translate_only,
        args.mux_only,
    ]
    if sum(stage_flags) > 1:
        parser.error("only one stage-only flag may be used at a time")

    return args


def _parse_langs(langs_arg: str) -> list[str]:
    langs = [x.strip() for x in langs_arg.split(",") if x.strip()]
    for lang in langs:
        if lang not in config.TRANSLATION_LANGS:
            print(f"error: unsupported language: {lang}", file=sys.stderr)
            raise SystemExit(1)
    return langs


def _resolve_workdir(args: argparse.Namespace, out_dir: Path) -> Workdir:
    if args.mux_only and not args.workdir:
        print("error: --mux-only requires --workdir", file=sys.stderr)
        raise SystemExit(1)

    if args.workdir:
        return Workdir(Path(args.workdir).resolve())

    if args.url:
        title = download.fetch_title(args.url)
        sanitized = download.sanitize_title(title, args.url)
        return Workdir((out_dir / sanitized).resolve())

    print("error: --workdir required when URL is not provided", file=sys.stderr)
    raise SystemExit(1)


def _isolated_stage(args: argparse.Namespace) -> str | None:
    # Stage flags are the keys of ISOLATED_STAGES (single source of truth).
    for flag in ISOLATED_STAGES:
        if getattr(args, flag):
            return flag
    return None


def _print_summary(
    workdir: Workdir,
    *,
    muxed_path: Path | None = None,
    cost_line: str | None = None,
) -> None:
    print("Outputs:")
    print(f"  workdir:  {workdir.root}")

    for cli_lang in config.LANGS:
        path = workdir.find_srt(cli_lang)
        if path is not None:
            print(f"  {path.name}:   {path.resolve()}")

    if muxed_path and muxed_path.is_file():
        print(f"  video:    {muxed_path.resolve()}")

    if cost_line:
        print(cost_line)

    print(
        "\nSamsung's stock player and Google Photos ignore muxed soft subs — "
        "use VLC or MX Player."
    )


# Each stage runs only when its output is missing (or --force); the Workdir
# says which. Stage modules themselves always do the work they are asked to.


def _download(ctx: RunContext) -> RunResult:
    if ctx.args.skip_download:
        return RunResult()
    if not ctx.force and ctx.workdir.downloaded():
        return RunResult()
    if not ctx.args.url:
        print(
            f"error: YouTube URL required to download into {ctx.workdir.root} "
            "(or pass --skip-download to use a video already there)",
            file=sys.stderr,
        )
        raise SystemExit(1)
    download.run_download(ctx.workdir, ctx.args.url, redownload=ctx.force)
    return RunResult()


def _transcribe(ctx: RunContext) -> RunResult:
    if ctx.force or not ctx.workdir.transcribed():
        transcribe.run_transcribe(ctx.workdir, vad=not ctx.args.no_vad, asr=ctx.args.asr)
    return RunResult()


def _segment(ctx: RunContext) -> RunResult:
    if ctx.force or not ctx.workdir.segmented():
        segment.run_segment(ctx.workdir)
    return RunResult()


def _translate(ctx: RunContext) -> RunResult:
    pending = [
        lang for lang in ctx.langs if ctx.force or not ctx.workdir.translated(lang)
    ]
    if not pending:
        return RunResult()
    cost_line = translate.run_translate(
        ctx.workdir, pending, engine=ctx.args.engine_translate
    )
    return RunResult(cost_line=cost_line)


def _mux(ctx: RunContext) -> RunResult:
    mp4 = ctx.args.mp4
    if ctx.force or not ctx.workdir.muxed(ctx.langs, mp4=mp4):
        mux.run_mux(ctx.workdir, ctx.langs, mp4=mp4, keep_source=ctx.args.keep_source)
    return RunResult(muxed_path=ctx.workdir.output_video(mp4=mp4))


def _run_full_pipeline(ctx: RunContext) -> RunResult:
    stages = [_download, _transcribe, _segment, _translate]
    if not ctx.args.no_mux:
        stages.append(_mux)
    result = RunResult()
    for stage in stages:
        step = stage(ctx)
        result = RunResult(
            muxed_path=step.muxed_path or result.muxed_path,
            cost_line=step.cost_line or result.cost_line,
        )
    return result


ISOLATED_STAGES: dict[str, Callable[[RunContext], RunResult]] = {
    "download_only": _download,
    "transcribe_only": _transcribe,
    "segment_only": _segment,
    "translate_only": _translate,
    "mux_only": _mux,
}


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    out_dir = Path(args.out).resolve()
    print(f"Output directory: {out_dir}")

    requested_langs = _parse_langs(args.langs)
    workdir = _resolve_workdir(args, out_dir)
    ctx = RunContext(args=args, workdir=workdir, langs=requested_langs)

    stage = _isolated_stage(args)
    if stage is not None:
        result = ISOLATED_STAGES[stage](ctx)
    else:
        result = _run_full_pipeline(ctx)

    _print_summary(
        workdir,
        muxed_path=result.muxed_path,
        cost_line=result.cost_line,
    )


if __name__ == "__main__":
    main()
