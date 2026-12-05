"""Stage: Segment word timestamps into professional subtitle cues.

Groups words into cues and splits cues that can't be read in time; the
wrapping and timing rules themselves live in ksub.layout.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import srt

from ksub import config
from ksub.layout import (
    Cue,
    apply_min_duration,
    enforce_gaps,
    extend_for_reading_speed,
    latest_end,
    len_raw,
    needed_duration,
    reading_speed,
    wrap_text_lines,
)
from ksub.types import Word, read_words
from ksub.workdir import Workdir

SENTENCE_END = {".", "?", "!", "。", "？", "！"}


@dataclass
class RawCue(Cue):
    """A Korean cue that still knows its words, so it can be split."""

    words: list[Word] = field(default_factory=list)


def _join_words(words: list[Word]) -> str:
    return " ".join(w["word"] for w in words)


def _ends_sentence(word: str) -> bool:
    stripped = word.rstrip()
    return bool(stripped) and stripped[-1] in SENTENCE_END


def segment_words(words: list[Word], lang: config.Lang | None = None) -> list[RawCue]:
    """Greedy timestamp-aware segmentation into cues laid out for lang (default: source)."""
    lang = lang or config.get_lang(config.SOURCE_LANG)
    max_chars_per_line = lang.max_chars_per_line
    max_chars_per_cue = max_chars_per_line * 2

    cues: list[RawCue] = []
    current: list[Word] = []

    for i, word_entry in enumerate(words):
        if current:
            test_text = _join_words(current + [word_entry])
            if len_raw(test_text) > max_chars_per_cue:
                cues.append(_make_raw_cue(current))
                current = []

        current.append(word_entry)
        cue_end = current[-1]["end"]
        cue_start = current[0]["start"]
        duration = cue_end - cue_start

        should_close = False
        if _ends_sentence(word_entry["word"]) and duration >= config.MIN_CUE_DURATION_BEFORE_SENTENCE_BREAK:
            should_close = True
        if i + 1 < len(words):
            gap = words[i + 1]["start"] - word_entry["end"]
            if gap > config.PAUSE_GAP_SECONDS:
                should_close = True
        if duration >= config.MAX_CUE_DURATION:
            should_close = True

        if should_close:
            cues.append(_make_raw_cue(current))
            current = []

    if current:
        cues.append(_make_raw_cue(current))

    wrapped = [_wrap_cue_text(c, max_chars_per_line) for c in cues]
    return _timing_fix(wrapped, lang.reading_speed, max_chars_per_line)


def _make_raw_cue(words: list[Word]) -> RawCue:
    text = _join_words(words)
    return RawCue(
        words=list(words),
        text=text,
        start=words[0]["start"],
        end=words[-1]["end"],
    )


def _wrap_cue_text(cue: RawCue, max_per_line: int) -> RawCue:
    text = wrap_text_lines(cue.text, max_per_line)
    return RawCue(words=cue.words, text=text, start=cue.start, end=cue.end)


def _half_can_meet_reading_speed(
    half: RawCue,
    max_end: float,
    speed: float,
) -> bool:
    trial = RawCue(words=half.words, text=half.text, start=half.start, end=half.end)
    cap = min(max_end, trial.start + config.MAX_CUE_DURATION)
    needed_end = trial.start + needed_duration(trial, speed)
    trial.end = min(max(needed_end, trial.end, trial.start + config.MIN_CUE_DURATION), cap)
    return reading_speed(trial) <= speed


def _best_split_index(
    cue: RawCue,
    speed: float,
    max_end: float,
) -> int | None:
    if len(cue.words) < 2:
        return None

    best_idx: int | None = None
    best_score = float("inf")
    for split_at in range(1, len(cue.words)):
        left = _make_raw_cue(cue.words[:split_at])
        right = _make_raw_cue(cue.words[split_at:])
        left_max = right.start - config.MIN_CUE_GAP
        right_max = max_end
        if not _half_can_meet_reading_speed(left, left_max, speed):
            continue
        if not _half_can_meet_reading_speed(right, right_max, speed):
            continue
        left_needed = needed_duration(left, speed)
        right_needed = needed_duration(right, speed)
        left_natural = left.end - left.start
        right_natural = right.end - right.start
        score = max(0, left_needed - left_natural) + max(0, right_needed - right_natural)
        if score < best_score:
            best_score = score
            best_idx = split_at
    return best_idx


def _split_cue(
    cue: RawCue,
    split_at: int,
    max_per_line: int,
) -> tuple[RawCue, RawCue]:
    left = _wrap_cue_text(_make_raw_cue(cue.words[:split_at]), max_per_line)
    right = _wrap_cue_text(_make_raw_cue(cue.words[split_at:]), max_per_line)
    return left, right


def _timing_fix(
    cues: list[RawCue],
    speed: float,
    max_per_line: int,
) -> list[RawCue]:
    if not cues:
        return cues

    result = [
        RawCue(words=c.words, text=c.text, start=c.start, end=c.end) for c in cues
    ]
    apply_min_duration(result)
    enforce_gaps(result)

    unresolved: list[int] = []
    i = 0
    safety = 0
    max_ops = len(result) * 20

    while i < len(result):
        safety += 1
        if safety > max_ops:
            break

        cue = result[i]
        if cue.end - cue.start > config.MAX_CUE_DURATION:
            cue.end = cue.start + config.MAX_CUE_DURATION

        if extend_for_reading_speed(result, i, speed):
            i += 1
            continue

        split_at = _best_split_index(cue, speed, latest_end(result, i))
        if split_at is not None:
            left, right = _split_cue(cue, split_at, max_per_line)
            result[i : i + 1] = [left, right]
            apply_min_duration(result)
            continue

        unresolved.append(i + 1)
        i += 1

    enforce_gaps(result)

    if unresolved:
        sample = ", ".join(str(n) for n in unresolved[:5])
        suffix = f" (and {len(unresolved) - 5} more)" if len(unresolved) > 5 else ""
        print(
            f"warning: {len(unresolved)} cue(s) exceed reading speed after split/extend "
            f"(e.g. {sample}{suffix})",
            file=sys.stderr,
        )

    return result


def raw_cues_to_srt(cues: list[RawCue]) -> list[srt.Subtitle]:
    """Convert raw cues to srt.Subtitle objects."""
    subtitles: list[srt.Subtitle] = []
    for idx, cue in enumerate(cues, start=1):
        subtitles.append(
            srt.Subtitle(
                index=idx,
                start=timedelta(seconds=cue.start),
                end=timedelta(seconds=cue.end),
                content=cue.text,
            )
        )
    return subtitles


def run_segment(workdir: Workdir) -> None:
    """Run the segment stage: words.json → <basename>.ko.srt."""
    if not workdir.has(workdir.words):
        print(f"error: expected {workdir.words}", file=sys.stderr)
        raise SystemExit(1)

    words = read_words(workdir.words)
    cues = segment_words(words, config.get_lang(config.SOURCE_LANG))
    subtitles = raw_cues_to_srt(cues)

    out_path = workdir.srt(config.SOURCE_LANG)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(subtitles))
    workdir.srt_written(config.SOURCE_LANG)
