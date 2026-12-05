"""Tests for the cue layout rules shared by every track."""

from __future__ import annotations

from ksub import config
from ksub.layout import Cue, enforce_gaps, fit_track, len_latin, wrap_text_lines


def test_enforce_gaps_trims_overlap_even_below_min_duration():
    cues = [Cue(0.0, 1.2, "a"), Cue(0.6, 1.6, "b")]
    enforce_gaps(cues)
    assert cues[0].end == 0.6 - config.MIN_CUE_GAP
    assert cues[1].start == 0.6


def test_enforce_gaps_nudges_cue_that_starts_with_previous():
    cues = [Cue(1.0, 2.0, "a"), Cue(1.0, 2.0, "b")]
    enforce_gaps(cues)
    assert cues[0].end > cues[0].start
    assert cues[1].start >= cues[0].end + config.MIN_CUE_GAP
    assert cues[1].end > cues[1].start


def test_fit_track_caps_last_cue_at_max_duration():
    zh = config.get_lang("zh")
    cues = [Cue(0.0, 1.0, "很" * 200)]
    too_fast = fit_track(cues, zh)
    assert cues[0].end == config.MAX_CUE_DURATION
    assert too_fast == [0]


def test_fit_track_extends_up_to_next_cue_gap():
    en = config.get_lang("en")
    text = "This sentence is quite a bit too long to read"
    cues = [Cue(0.0, 1.0, text), Cue(2.0, 4.0, "ok")]
    too_fast = fit_track(cues, en)
    assert cues[0].end == 2.0 - config.MIN_CUE_GAP
    assert too_fast == [0]
    assert len_latin(text) / en.reading_speed > cues[0].end


def test_fit_track_extends_only_as_far_as_needed():
    en = config.get_lang("en")
    cues = [Cue(0.0, 0.5, "Twenty chars of text"), Cue(10.0, 11.0, "ok")]
    assert fit_track(cues, en) == []
    assert cues[0].end == len_latin("Twenty chars of text") / en.reading_speed


def test_fit_track_rewraps_long_lines():
    zh = config.get_lang("zh")
    cues = [Cue(0.0, 7.0, "这是 一个 很长 很长 很长 的 句子 需要 换行 显示 在 屏幕 上")]
    fit_track(cues, zh)
    lines = cues[0].text.split("\n")
    assert len(lines) == 2
    assert all(len(line) <= zh.max_chars_per_line for line in lines)


def test_wrap_flattens_three_lines_into_two():
    assert wrap_text_lines("one\ntwo\nthree", 21) == "one two three"
    wrapped = wrap_text_lines("aaaa bbbb\ncccc\ndddd", 10)
    assert wrapped.count("\n") == 1
    assert "\n\n" not in wrapped
