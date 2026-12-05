"""Cue layout: line wrapping and on-screen timing rules for any subtitle track.

One set of rules for the Korean track (built from words in segment) and the
translated tracks (re-fitted after translation): at most two lines of
lang.max_chars_per_line, at most lang.reading_speed Latin-equivalent chars per
second where time allows, MIN_CUE_DURATION / MAX_CUE_DURATION, and a
MIN_CUE_GAP between cues so they never overlap.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from ksub import config

# Shortest cue the gap rule may leave when two cues start almost together.
_MIN_VISIBLE = 0.01


@dataclass
class Cue:
    start: float
    end: float
    text: str


def len_raw(text: str) -> int:
    """Raw character count — every character counts as 1."""
    return len(text)


def len_latin(text: str) -> int:
    """Latin-equivalent count for reading-speed checks (CJK counts double)."""
    return sum(2 if _is_cjk_wide(ch) else 1 for ch in text)


def _is_cjk_wide(ch: str) -> bool:
    code = ord(ch)
    return (
        0xAC00 <= code <= 0xD7A3  # Hangul syllables
        or 0x4E00 <= code <= 0x9FFF  # CJK unified
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x3000 <= code <= 0x303F  # CJK punctuation
        or 0xFF00 <= code <= 0xFFEF  # full-width forms
        or 0x3130 <= code <= 0x318F  # Hangul compatibility jamo
        or 0x1100 <= code <= 0x11FF  # Hangul jamo
    )


def wrap_text_lines(text: str, max_per_line: int) -> str:
    """Break text into at most two balanced lines at spaces.

    Text already in at most two lines that fit is kept as written.
    """
    lines = text.split("\n")
    if len(lines) <= 2 and all(len_raw(line) <= max_per_line for line in lines):
        return text

    flat = " ".join(line.strip() for line in lines if line.strip())
    tokens = flat.split(" ")
    for token in tokens:
        if len(token) > config.LONG_TOKEN_WARN_CHARS:
            print(
                f"warning: long token ({len(token)} chars): {token[:30]}...",
                file=sys.stderr,
            )

    if len_raw(flat) <= max_per_line:
        return flat

    best_split: int | None = None
    best_diff = float("inf")
    for split_at in range(1, len(tokens)):
        line1 = " ".join(tokens[:split_at])
        line2 = " ".join(tokens[split_at:])
        if len_raw(line1) > max_per_line or len_raw(line2) > max_per_line:
            continue
        diff = abs(len_raw(line1) - len_raw(line2))
        if diff < best_diff:
            best_diff = diff
            best_split = split_at

    if best_split is None:
        best_split = max(1, len(tokens) // 2)
    return " ".join(tokens[:best_split]) + "\n" + " ".join(tokens[best_split:])


def reading_speed(cue: Cue) -> float:
    duration = cue.end - cue.start
    if duration <= 0:
        return float("inf")
    return len_latin(cue.text) / duration


def needed_duration(cue: Cue, speed: float) -> float:
    return len_latin(cue.text) / speed


def latest_end(cues: list[Cue], index: int) -> float:
    """Latest end for cues[index]: MAX_CUE_DURATION, and MIN_CUE_GAP before the next cue."""
    cue = cues[index]
    limit = cue.start + config.MAX_CUE_DURATION
    if index + 1 < len(cues):
        limit = min(limit, cues[index + 1].start - config.MIN_CUE_GAP)
    return limit


def extend_for_reading_speed(cues: list[Cue], index: int, speed: float) -> bool:
    """Lengthen cues[index] toward latest_end until readable; True if it now is."""
    cue = cues[index]
    if reading_speed(cue) <= speed:
        return True
    new_end = min(cue.start + needed_duration(cue, speed), latest_end(cues, index))
    if new_end > cue.end:
        cue.end = new_end
    return reading_speed(cue) <= speed


def apply_min_duration(cues: list[Cue]) -> None:
    """Lengthen short cues to MIN_CUE_DURATION where the next cue allows."""
    for i, cue in enumerate(cues):
        if cue.end - cue.start < config.MIN_CUE_DURATION:
            new_end = min(cue.start + config.MIN_CUE_DURATION, latest_end(cues, i))
            cue.end = max(cue.end, new_end)


def enforce_gaps(cues: list[Cue]) -> None:
    """Leave MIN_CUE_GAP between consecutive cues; never let them overlap.

    The gap wins over MIN_CUE_DURATION: overlapping cues stack on screen. If a
    cue starts (almost) together with the previous one, it is nudged later.
    """
    for i in range(len(cues) - 1):
        cur, nxt = cues[i], cues[i + 1]
        limit = nxt.start - config.MIN_CUE_GAP
        if cur.end > limit:
            cur.end = max(limit, cur.start + _MIN_VISIBLE)
        if nxt.start < cur.end + config.MIN_CUE_GAP:
            nxt.start = cur.end + config.MIN_CUE_GAP
            nxt.end = max(nxt.end, nxt.start + _MIN_VISIBLE)
    for cue in cues:
        if cue.end <= cue.start:
            cue.end = cue.start + _MIN_VISIBLE


def fit_track(cues: list[Cue], lang: config.Lang) -> list[int]:
    """Re-fit a finished track whose text can't be re-split (a translation).

    Wraps each cue to lang and extends it toward the next cue for reading
    speed. Returns the indexes of cues still too fast to read.
    """
    for cue in cues:
        cue.text = wrap_text_lines(cue.text, lang.max_chars_per_line)
    return [
        i for i in range(len(cues))
        if not extend_for_reading_speed(cues, i, lang.reading_speed)
    ]
