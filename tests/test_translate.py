"""Tests for translation ID validation and newline preservation."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import srt

from ksub import config
from ksub.translate import (
    MAX_RETRIES,
    TranslationSession,
    _call_engine_with_api_retry,
    _as_id,
    _clean_result,
    _context_after,
    _loads_translation_json,
    _parse_gemini_json,
    translate_cues,
    translate_srt,
)


def test_call_engine_with_api_retry_recovers_from_transient_error():
    try:
        from google.genai import errors
    except ImportError:
        pytest.skip("google-genai not installed")

    batch = [{"id": 1, "text": "안녕"}]
    session = TranslationSession(engine="gemini")
    calls = []

    def fake_call(sess, batch, system_prompt, context):
        calls.append(1)
        if len(calls) == 1:
            raise errors.ServerError(
                503,
                {
                    "error": {
                        "code": 503,
                        "message": "high demand",
                        "status": "UNAVAILABLE",
                    }
                },
            )
        return [{"id": 1, "translation": "你好"}]

    with patch("ksub.translate._call_engine", side_effect=fake_call):
        with patch("ksub.gemini.time.sleep"):
            result = _call_engine_with_api_retry(
                session, batch, "prompt", ""
            )

    assert result == [{"id": 1, "translation": "你好"}]
    assert len(calls) == 2


def test_loads_translation_json_strips_markdown_fence():
    payload = '```json\n[{"id": 1, "translation": "你好"}]\n```'
    assert _loads_translation_json(payload) == [{"id": 1, "translation": "你好"}]


def test_parse_gemini_json_uses_parsed_field():
    resp = type("Resp", (), {"parsed": [{"id": 1, "translation": "你好"}], "text": None})()
    assert _parse_gemini_json(resp) == [{"id": 1, "translation": "你好"}]


def test_parse_gemini_json_falls_back_to_text():
    payload = '[{"id": 1, "translation": "你好"}]'
    resp = type("Resp", (), {"parsed": None, "text": payload})()
    assert _parse_gemini_json(resp) == [{"id": 1, "translation": "你好"}]


def test_parse_gemini_json_raises_when_text_missing():
    resp = type(
        "Resp",
        (),
        {
            "parsed": None,
            "text": None,
            "candidates": [],
            "prompt_feedback": None,
        },
    )()
    with pytest.raises(json.JSONDecodeError, match="no text"):
        _parse_gemini_json(resp)


def test_call_gemini_uses_minimal_thinking():
    session = TranslationSession(engine="gemini")
    captured: dict = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return type(
                "Resp",
                (),
                {
                    "parsed": [{"id": 1, "translation": "你好"}],
                    "text": None,
                    "usage_metadata": None,
                },
            )()

    session._gemini_client = type("Client", (), {"models": FakeModels()})()

    from ksub.translate import _call_gemini

    result = _call_gemini(session, [{"id": 1, "text": "안녕"}], "prompt")
    assert result == [{"id": 1, "translation": "你好"}]
    assert captured["config"]["thinking_config"] == {
        "thinking_level": config.GEMINI_THINKING_LEVEL,
    }


def test_clean_result_checks_the_whole_shape():
    batch = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
    good = [{"id": 2, "translation": "b"}, {"id": 1, "translation": "a"}]
    assert _clean_result(batch, good) == (good, None)

    def problem(result):
        cleaned, why = _clean_result(batch, result)
        assert cleaned is None
        return why

    assert "missing IDs [2]" in problem([{"id": 1, "translation": "a"}])
    assert "unexpected IDs [3]" in problem([{"id": 1, "translation": "a"}, {"id": 3, "translation": "c"}])
    assert "duplicate" in problem(good + [{"id": 1, "translation": "a"}])
    assert "without a text translation" in problem([{"id": 1}, {"id": 2, "translation": "b"}])
    assert "invalid ID [1]" in problem([{"id": [1], "translation": "a"}, {"id": 2, "translation": "b"}])
    assert "invalid ID True" in problem([{"id": True, "translation": "a"}, {"id": 2, "translation": "b"}])
    assert "JSON array" in problem("not a list")


def test_clean_result_normalises_ids_and_unwraps_objects():
    batch = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
    expected = [{"id": 1, "translation": "a"}, {"id": 2, "translation": "b"}]
    stringly = [{"id": "1", "translation": "a"}, {"id": 2.0, "translation": "b"}]
    assert _clean_result(batch, stringly) == (expected, None)
    # Ollama's JSON mode tends to wrap the array in an object.
    assert _clean_result(batch, {"translations": stringly}) == (expected, None)
    one = [{"id": 7, "text": "x"}]
    assert _clean_result(one, {"id": "7", "translation": "y"}) == ([{"id": 7, "translation": "y"}], None)


@pytest.mark.parametrize(
    "value, expected",
    [(3, 3), (3.0, 3), ("3", 3), (" 3 ", 3), ("03", 3), ("-3", -3), ("٣", 3),
     (True, None), (3.5, None), ("³", None), ("①", None), ("1" * 5000, None), ([1], None), (None, None)],
)
def test_as_id(value, expected):
    assert _as_id(value) == expected


def test_lone_item_with_a_list_field_is_still_one_item():
    one = [{"id": 1, "text": "a"}]
    reply = {"id": 1, "translation": "x", "alternatives": ["y", "z"]}
    assert _clean_result(one, reply) == ([{"id": 1, "translation": "x"}], None)
    cleaned, problem = _clean_result([{"id": 1, "text": "a"}, {"id": 2, "text": "b"}], reply)
    assert cleaned is None and "missing IDs [2]" in problem


def test_context_after_keeps_the_last_cues():
    results = [{"id": i, "translation": f"行{i}"} for i in range(10)]
    lines = _context_after("旧1\n旧2", results).split("\n")
    assert lines == [f"行{i}" for i in range(10 - config.TRANSLATION_CONTEXT_LINES, 10)]
    assert _context_after("旧", [{"id": 1, "translation": "上\n下"}]) == "旧\n上 下"


def test_translate_cues_preserves_newlines(tmp_path: Path):
    ko_path = tmp_path / "ko.srt"
    cues = [
        srt.Subtitle(index=1, start=timedelta(seconds=0), end=timedelta(seconds=2), content="첫 줄\n둘째 줄"),
        srt.Subtitle(index=2, start=timedelta(seconds=2), end=timedelta(seconds=4), content="단일"),
    ]
    with open(ko_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(cues))

    session = TranslationSession(engine="gemini")

    def fake_gemini(sess, batch, system_prompt, context=""):
        return [
            {
                "id": item["id"],
                "translation": item["text"]
                .replace("첫 줄", "第一行")
                .replace("둘째 줄", "第二行")
                .replace("단일", "单行"),
            }
            for item in batch
        ]

    with patch("ksub.translate._call_gemini", side_effect=fake_gemini):
        with patch("ksub.translate.check_gemini_prerequisites"):
            out_path = tmp_path / "zh.srt"
            translate_srt(
                str(ko_path),
                config.get_lang("zh"),
                str(out_path),
                session,
            )

    with open(out_path, encoding="utf-8") as f:
        result = list(srt.parse(f.read()))

    assert len(result) == 2
    assert result[0].index == 1
    assert result[0].start == cues[0].start
    assert result[0].end >= cues[0].end
    assert "\n" in result[0].content
    assert result[1].content


def test_translate_cues_retries_on_id_mismatch():
    batch = [{"id": 1, "text": "안녕"}]
    session = TranslationSession(engine="gemini")
    calls = []

    def fake_call(sess, batch, system_prompt, context):
        calls.append(1)
        if len(calls) == 1:
            return [{"id": 99, "translation": "wrong"}]
        return [{"id": 1, "translation": "你好"}]

    with patch("ksub.translate._call_engine", side_effect=fake_call):
        with patch("ksub.translate.check_gemini_prerequisites"):
            result = translate_cues(batch, config.get_lang("zh").system_prompt, session)

    assert result == [{"id": 1, "translation": "你好"}]
    assert len(calls) == 2


def test_translate_cues_reports_json_failure_after_retries(capsys):
    batch = [{"id": 1, "text": "안녕"}]
    session = TranslationSession(engine="gemini")
    calls = []

    def fake_call(sess, batch, system_prompt, context):
        calls.append(1)
        raise json.JSONDecodeError("bad json", "not json", 0)

    with patch("ksub.translate._call_engine", side_effect=fake_call):
        with patch("ksub.translate.check_gemini_prerequisites"):
            with pytest.raises(SystemExit):
                translate_cues(batch, config.get_lang("zh").system_prompt, session)

    captured = capsys.readouterr()
    assert len(calls) == MAX_RETRIES
    assert "translation JSON parse failed" in captured.err
    assert "translation ID mismatch" not in captured.err


def test_persistent_id_mismatch_splits_the_batch(capsys):
    # The model drops the last cue of any batch longer than two.
    batch = [{"id": i, "text": f"줄{i}"} for i in range(1, 6)]
    session = TranslationSession(engine="gemini")
    sizes = []

    def fake_call(sess, batch, system_prompt, context):
        sizes.append(len(batch))
        kept = batch[:-1] if len(batch) > 2 else batch
        return [{"id": item["id"], "translation": f"行{item['id']}"} for item in kept]

    with patch("ksub.translate._call_engine", side_effect=fake_call):
        with patch("ksub.translate.check_gemini_prerequisites"):
            result = translate_cues(batch, config.get_lang("zh").system_prompt, session)

    assert [item["id"] for item in result] == [1, 2, 3, 4, 5]
    assert sizes[:MAX_RETRIES] == [5] * MAX_RETRIES
    err = capsys.readouterr().err
    assert "Translation cues 1–5: ID mismatch (missing IDs [5])" in err
    assert "splitting into 2+3 cues" in err


def test_single_cue_id_mismatch_stops_the_run(capsys):
    batch = [{"id": 7, "text": "안녕"}]
    session = TranslationSession(engine="gemini")

    with patch("ksub.translate._call_engine", return_value=[{"id": 99, "translation": "x"}]):
        with patch("ksub.translate.check_gemini_prerequisites"):
            with pytest.raises(SystemExit):
                translate_cues(batch, config.get_lang("zh").system_prompt, session)

    assert "translation of cue 7 failed: ID mismatch (missing IDs [7], unexpected IDs [99])" in (
        capsys.readouterr().err
    )


def test_persistent_bad_json_splits_and_right_half_gets_left_context():
    batch = [{"id": i, "text": f"줄{i}"} for i in range(1, 5)]
    session = TranslationSession(engine="gemini")
    contexts = {}

    def fake_call(sess, batch, system_prompt, context):
        if len(batch) > 2:
            raise json.JSONDecodeError("bad", "doc", 0)
        contexts[batch[0]["id"]] = context
        return [{"id": item["id"], "translation": f"行{item['id']}\n二"} for item in batch]

    with patch("ksub.translate._call_engine", side_effect=fake_call):
        with patch("ksub.translate.check_gemini_prerequisites"):
            result = translate_cues(batch, config.get_lang("zh").system_prompt, session)

    assert [item["id"] for item in result] == [1, 2, 3, 4]
    assert contexts[1] == ""
    assert contexts[3] == "行1 二\n行2 二"  # one line per translated cue
