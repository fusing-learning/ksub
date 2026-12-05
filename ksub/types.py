"""Shared typed contracts between pipeline stages."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from ksub import config

_REPETITIVE_LATIN = re.compile(
    r"^([a-zA-Z]{2,12}?)(?:\1){"
    + str(config.REPETITIVE_HALLUCINATION_MIN_REPEATS - 1)
    + r",}",
)


class Word(TypedDict):
    word: str
    start: float
    end: float


@dataclass
class Transcript:
    """What a transcriber returns: words on the original audio timeline."""

    words: list[Word]
    # One-line cost summary for paid engines; None for local ones.
    cost_line: str | None = None


class CueInput(TypedDict):
    id: int
    text: str


class TranslationResult(TypedDict):
    id: int
    translation: str


class WordValidationError(ValueError):
    """Raised when words.json entries do not match the expected contract."""


def normalize_words(words: list[Word]) -> None:
    """Normalize words.json timestamp values in place."""
    for i, w in enumerate(words):
        try:
            w["start"] = float(w["start"])
            w["end"] = float(w["end"])
        except (KeyError, TypeError, ValueError):
            raise WordValidationError(
                f"words.json entry {i} has invalid start/end"
            ) from None


def _repetitive_hallucination_pattern(word: str) -> str | None:
    """Return the repeated Latin pattern if word looks like a stuck ASR loop."""
    stripped = word.strip()
    if len(stripped) < config.REPETITIVE_HALLUCINATION_MIN_CHARS:
        return None

    match = re.match(r"^([^\w]*)(.+)$", stripped, re.UNICODE)
    core = match.group(2) if match else stripped
    found = _REPETITIVE_LATIN.match(core) or _REPETITIVE_LATIN.match(core.lower())
    if found is None:
        return None
    return found.group(1)


def sanitize_cue_text(text: str) -> tuple[str, bool]:
    """Collapse stuck ASR loops in subtitle text to a short ellipsis."""
    pattern = _repetitive_hallucination_pattern(text)
    if pattern is None:
        return text, False

    match = re.match(r"^([^\w]*)(.+)$", text.strip(), re.UNICODE)
    prefix = match.group(1) if match else ""
    return f"{prefix}…", True


def clean_whisper_hallucinations(words: list[Word]) -> list[str]:
    """Drop stuck Latin repetition loops; return human-readable warnings."""
    warnings: list[str] = []
    kept: list[Word] = []

    for i, entry in enumerate(words):
        pattern = _repetitive_hallucination_pattern(entry["word"])
        if pattern is None:
            kept.append(entry)
            continue

        gap_after = (
            words[i + 1]["start"] - entry["end"] if i + 1 < len(words) else None
        )
        msg = (
            f"removed repetitive hallucination at {entry['start']:.1f}s "
            f"({len(entry['word'])} chars, pattern {pattern!r})"
        )
        if (
            gap_after is not None
            and gap_after >= config.REPETITIVE_HALLUCINATION_GAP_WARN_SECONDS
        ):
            msg += (
                f"; {gap_after:.1f}s until next speech — "
                "some dialogue may be missing"
            )
        warnings.append(msg)

    words[:] = kept
    return warnings


def validate_words(words: list[Word]) -> None:
    """Validate words.json before segmentation."""
    if len(words) < 1:
        raise WordValidationError("words.json has no entries")
    for i, w in enumerate(words):
        try:
            start = w["start"]
            end = w["end"]
        except (KeyError, TypeError):
            raise WordValidationError(
                f"words.json entry {i} has invalid start/end"
            ) from None
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise WordValidationError(
                f"words.json entry {i} has invalid start/end"
            )
        if start >= end:
            raise WordValidationError(
                f"words.json entry {i} has invalid start/end"
            )
        word = w.get("word")
        if not isinstance(word, str) or not word.strip():
            raise WordValidationError(f"words.json entry {i} missing 'word' text")


def _prepared(words: list[Word]) -> list[Word]:
    """Normalize, drop stuck ASR loops (warning on stderr), and validate; exit on bad data."""
    try:
        normalize_words(words)
        for warning in clean_whisper_hallucinations(words):
            print(f"warning: {warning}", file=sys.stderr)
        validate_words(words)
    except WordValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    return words


def write_words(path: Path, words: list[Word]) -> None:
    """Clean and validate ASR words, then write words.json."""
    _prepared(words)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(words, f, ensure_ascii=False, indent=2)


def read_words(path: Path) -> list[Word]:
    """Read words.json, re-cleaning it in case it was hand-edited or written by an older version."""
    with open(path, encoding="utf-8") as f:
        words: list[Word] = json.load(f)
    return _prepared(words)
