"""Stage: Translate Korean subtitles to target languages."""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import srt

from ksub import config, gemini
from ksub.workdir import Workdir
from ksub.layout import Cue, fit_track
from ksub.types import CueInput, TranslationResult, sanitize_cue_text

MAX_RETRIES = 2


@dataclass
class TranslationSession:
    """Per-run translation state (client, token usage, cost summary)."""

    engine: str
    usage: gemini.Usage = field(default_factory=gemini.Usage)
    cost_line: str | None = None
    prerequisites_checked: bool = False
    # Injected by tests; production uses the shared client from ksub.gemini.
    _gemini_client: object | None = field(default=None, repr=False)

    def gemini_client(self):
        return self._gemini_client or gemini.client()


def check_gemini_prerequisites() -> None:
    """Verify google-genai is importable and GEMINI_API_KEY is set."""
    gemini.require(
        "translation",
        'pass --engine-translate ollama, or --langs "" to skip translation',
    )


def check_ollama_prerequisites() -> None:
    """Verify Ollama is running and model is available."""
    url = f"{config.OLLAMA_BASE_URL}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        print(f"error: Ollama not reachable at {config.OLLAMA_BASE_URL}", file=sys.stderr)
        raise SystemExit(1)

    models = [m.get("name", "") for m in data.get("models", [])]
    model_base = config.OLLAMA_MODEL.split(":")[0]
    if not any(m.startswith(model_base) or m == config.OLLAMA_MODEL for m in models):
        print(f"error: Ollama model not found — run: ollama pull {config.OLLAMA_MODEL}", file=sys.stderr)
        raise SystemExit(1)


def _build_user_content(batch: list[CueInput], context: str) -> str:
    user_content = ""
    if context:
        user_content += (
            "Previous context (do NOT translate — for register reference only):\n"
            f"{context}\n\n"
        )
    user_content += f"Translate these cues:\n{json.dumps(batch, ensure_ascii=False)}"
    return user_content


def _read_srt(path: Path) -> list[srt.Subtitle]:
    with open(path, encoding="utf-8-sig") as f:
        return list(srt.parse(f.read()))


def _write_srt(path: Path, cues: list[srt.Subtitle]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(srt.compose(cues))


def _ids_match(batch: list[CueInput], result: list[TranslationResult]) -> bool:
    input_ids = {item["id"] for item in batch}
    try:
        output_ids = {item["id"] for item in result}
    except (KeyError, TypeError):
        return False
    return input_ids == output_ids


def _call_engine_with_api_retry(
    session: TranslationSession,
    batch: list[CueInput],
    system_prompt: str,
    context: str,
    batch_num: int,
) -> list[TranslationResult]:
    """Call the translation engine, retrying transient Gemini/Ollama outages."""
    return gemini.call_with_retry(
        lambda: _call_engine(session, batch, system_prompt, context),
        label=f"Translation batch {batch_num}",
    )


def _gemini_response_diagnostics(resp: object) -> str:
    """Summarize why a Gemini response may lack parseable text."""
    parts: list[str] = []

    feedback = getattr(resp, "prompt_feedback", None)
    if feedback is not None:
        block_reason = getattr(feedback, "block_reason", None)
        if block_reason is not None:
            parts.append(f"prompt blocked ({block_reason})")
        safety = getattr(feedback, "safety_ratings", None) or []
        flagged = [
            f"{rating.category}={rating.probability}"
            for rating in safety
            if getattr(rating, "blocked", False)
        ]
        if flagged:
            parts.append("prompt safety: " + ", ".join(flagged))

    candidates = getattr(resp, "candidates", None) or []
    if not candidates:
        parts.append("no candidates returned")
    else:
        candidate = candidates[0]
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is not None:
            parts.append(f"finish_reason={finish_reason}")
        finish_message = getattr(candidate, "finish_message", None)
        if finish_message:
            parts.append(str(finish_message))

    return "; ".join(parts) if parts else "empty response text"


def _loads_translation_json(text: str) -> list[TranslationResult]:
    """Parse a JSON array from model output, tolerating minor formatting issues."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _parse_gemini_json(resp: object) -> list[TranslationResult]:
    """Parse JSON translation output from a Gemini response."""
    parsed = getattr(resp, "parsed", None)
    if isinstance(parsed, list):
        return parsed

    text = getattr(resp, "text", None)
    if not text:
        detail = _gemini_response_diagnostics(resp)
        raise json.JSONDecodeError(
            f"Gemini returned no text ({detail})",
            detail,
            0,
        )

    return _loads_translation_json(text)


def _call_gemini(
    session: TranslationSession,
    batch: list[CueInput],
    system_prompt: str,
    context: str = "",
) -> list[TranslationResult]:
    user_content = _build_user_content(batch, context)

    resp = session.gemini_client().models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[{"role": "user", "parts": [{"text": system_prompt + "\n\n" + user_content}]}],
        config={
            "response_mime_type": "application/json",
            "thinking_config": {"thinking_level": config.GEMINI_THINKING_LEVEL},
        },
    )

    usage = resp.usage_metadata
    if usage is not None:
        session.usage.add(
            usage.prompt_token_count,
            (usage.candidates_token_count or 0)
            + (getattr(usage, "thoughts_token_count", None) or 0),
        )

    return _parse_gemini_json(resp)


def _call_ollama(
    batch: list[CueInput],
    system_prompt: str,
    context: str = "",
) -> list[TranslationResult]:
    user_content = _build_user_content(batch, context)

    payload = json.dumps({
        "model": config.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "format": "json",
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())

    content = data["message"]["content"]
    return json.loads(content)


def _check_engine_prerequisites(session: TranslationSession) -> None:
    if session.prerequisites_checked:
        return
    if session.engine == "gemini":
        check_gemini_prerequisites()
    elif session.engine == "ollama":
        check_ollama_prerequisites()
    else:
        print(f"error: unknown translation engine: {session.engine}", file=sys.stderr)
        raise SystemExit(1)
    session.prerequisites_checked = True


def _call_engine(
    session: TranslationSession,
    batch: list[CueInput],
    system_prompt: str,
    context: str,
) -> list[TranslationResult]:
    if session.engine == "ollama":
        return _call_ollama(batch, system_prompt, context)
    return _call_gemini(session, batch, system_prompt, context)


def _translate_batch_with_retry(
    session: TranslationSession,
    batch: list[CueInput],
    system_prompt: str,
    context: str,
    batch_num: int,
) -> list[TranslationResult]:
    last_result: list[TranslationResult] | None = None
    last_json_error: json.JSONDecodeError | None = None

    for attempt in range(MAX_RETRIES):
        try:
            last_result = _call_engine_with_api_retry(
                session, batch, system_prompt, context, batch_num
            )
            if _ids_match(batch, last_result):
                return last_result
            print(
                f"Translation batch {batch_num}: ID mismatch, "
                f"retrying ({attempt + 1}/{MAX_RETRIES})",
                file=sys.stderr,
            )
        except json.JSONDecodeError as exc:
            last_json_error = exc
            print(
                f"Translation batch {batch_num}: JSON parse error, "
                f"retrying ({attempt + 1}/{MAX_RETRIES})",
                file=sys.stderr,
            )

    if last_json_error is not None and last_result is None:
        if len(batch) > 1:
            mid = len(batch) // 2
            print(
                f"Translation batch {batch_num}: JSON parse failed, "
                f"splitting into {len(batch[:mid])}+{len(batch[mid:])} cues",
                file=sys.stderr,
            )
            left = _translate_batch_with_retry(
                session, batch[:mid], system_prompt, context, batch_num
            )
            right_context = context
            if left:
                extra = "\n".join(item["translation"] for item in left)
                right_context = f"{context}\n{extra}".strip() if context else extra
            right = _translate_batch_with_retry(
                session, batch[mid:], system_prompt, right_context, batch_num
            )
            return left + right

        print(
            f"error: translation JSON parse failed after {MAX_RETRIES} attempts",
            file=sys.stderr,
        )
        raise SystemExit(1)

    input_ids = sorted(item["id"] for item in batch)
    try:
        output_ids = sorted(item["id"] for item in last_result) if last_result else []
    except Exception:
        output_ids = []
    print(
        f"error: translation ID mismatch — input IDs: {input_ids}, returned: {output_ids}",
        file=sys.stderr,
    )
    raise SystemExit(1)


def translate_cues(
    cues: list[CueInput],
    system_prompt: str,
    session: TranslationSession,
) -> list[TranslationResult]:
    """Translate cue dicts; returns [{"id": N, "translation": "..."}, ...]."""
    _check_engine_prerequisites(session)

    all_results: list[TranslationResult] = []
    context_lines: list[str] = []

    for batch_start in range(0, len(cues), config.BATCH_SIZE):
        batch = cues[batch_start : batch_start + config.BATCH_SIZE]
        batch_num = batch_start // config.BATCH_SIZE + 1
        context = "\n".join(context_lines[-config.TRANSLATION_CONTEXT_LINES :])
        result = _translate_batch_with_retry(
            session, batch, system_prompt, context, batch_num
        )
        all_results.extend(result)
        for item in result:
            context_lines.append(item["translation"])

    return all_results


def _finalize_cost_line(session: TranslationSession) -> None:
    if session.engine == "ollama":
        session.cost_line = (
            f"Translation: local (Ollama/{config.OLLAMA_MODEL}), no API cost"
        )
    else:
        session.cost_line = session.usage.summary(
            "Translation",
            rate_input=config.GEMINI_RATE_INPUT,
            rate_output=config.GEMINI_RATE_OUTPUT,
            model=config.GEMINI_MODEL,
        )


def translate_srt(
    ko_srt_path: str,
    lang: config.Lang,
    out_path: str,
    session: TranslationSession,
) -> None:
    """Parse ko.srt, translate, re-wrap, and write output SRT."""
    ko_path = Path(ko_srt_path)
    out = Path(out_path)
    subtitles = _read_srt(ko_path)

    cue_dicts: list[CueInput] = []
    for sub in subtitles:
        text, was_hallucination = sanitize_cue_text(sub.content)
        if was_hallucination:
            print(
                f"warning: cue {sub.index} collapsed repetitive hallucination "
                f"({len(sub.content)} chars) to {text!r} for translation",
                file=sys.stderr,
            )
        cue_dicts.append({"id": sub.index, "text": text})
    translations = translate_cues(cue_dicts, lang.system_prompt, session)
    trans_map = {item["id"]: item["translation"] for item in translations}

    cues: list[Cue] = []
    for sub in subtitles:
        translation = trans_map[sub.index]
        if translation.count("\n") > 1:
            print(
                f"warning: cue {sub.index} translation has more than one line break",
                file=sys.stderr,
            )
        cues.append(Cue(sub.start.total_seconds(), sub.end.total_seconds(), translation))

    too_fast = fit_track(cues, lang)
    for sub, cue in zip(subtitles, cues):
        sub.content = cue.text
        sub.end = srt.timedelta(seconds=cue.end)
    speed_warnings = [subtitles[i].index for i in too_fast]

    if speed_warnings:
        sample = ", ".join(str(n) for n in speed_warnings[:5])
        suffix = f" (and {len(speed_warnings) - 5} more)" if len(speed_warnings) > 5 else ""
        print(
            f"warning: {len(speed_warnings)} translated cue(s) exceed reading speed after re-wrap "
            f"(e.g. {sample}{suffix})",
            file=sys.stderr,
        )

    _write_srt(out, subtitles)


def run_translate(
    workdir: Workdir,
    langs: list[str],
    *,
    engine: str | None = None,
) -> str | None:
    """Translate the source track into each lang. Returns a cost summary if any ran."""
    if not langs:
        return None
    session = TranslationSession(engine=engine or config.TRANSLATION_ENGINE)
    ko_path = workdir.require_srt(config.SOURCE_LANG)

    for cli_lang in langs:
        translate_srt(str(ko_path), config.get_lang(cli_lang), str(workdir.srt(cli_lang)), session)
        workdir.srt_written(cli_lang)

    _finalize_cost_line(session)
    return session.cost_line
