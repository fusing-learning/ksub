# ksub — YouTube → Multilingual Subtitled Video

One command takes a YouTube URL (or a local video you prepare) and produces:

1. An editable Korean `.srt`
2. An editable Chinese (Simplified) `.srt` (default; English via `--langs en`)
3. A single `.mkv` with all subtitle tracks soft-muxed (toggleable in VLC / MX Player)

---

## What the pipeline does

`ksub` runs five independent stages. Each stage reads files from disk and writes new files, so you can re-run any step after hand-editing subtitles.

```
YouTube URL  (or local source.mkv)
      ↓
① Download      → source.mkv + audio.wav
      ↓
② Transcribe    → words.json
      ↓
③ Segment       → <basename>.ko.srt
      ↓
④ Translate     → <basename>.zh.srt (and/or <basename>.en.srt)
      ↓
⑤ Mux           → <basename>.mkv (inside workdir; source.mkv removed after mux)
```

### Stage 1: Download

- Fetches the video title and creates a workdir: `<out>/<sanitized_title>/`
- Downloads video as `source.mkv` via `yt-dlp`, using your Chrome cookies (helps with bot checks and age gates). If the cookies can't be read, ksub warns and retries without them. Set `KSUB_COOKIES_BROWSER=firefox` (or `safari`, `brave`, …) to use another browser, or `none` to skip cookies
- Extracts mono 16 kHz `audio.wav` for speech recognition

**Tools:** `yt-dlp`, `ffmpeg`

### Stage 2: Transcribe

- Runs Korean speech recognition with **word-level timestamps**
- Writes `words.json` (flat list of `{word, start, end}`)
- By default sends the audio to Google's **gemini-3.5-transcribe** model (needs `GEMINI_API_KEY`; roughly $0.25 per hour of audio, and ksub prints an estimate after the stage). Audio is uploaded in chunks of at most 25 minutes because the model silently cuts timestamped audio off at 30 minutes
- `--asr local` runs **mlx-whisper** on Apple Silicon instead (downloads a ~3 GB model on first run), falling back to **whisper.cpp** if mlx-whisper is unavailable
- With `--asr local`, **Silero VAD** runs first so applause, BGM, and silence never reach Whisper, which tends to invent text there (pass `--no-vad` to skip). Gemini gets the full audio instead: it handles non-speech itself, and VAD drops speech that has background music under it (in one 14-minute behind-the-scenes video, VAD cut three quarters of the dialogue)

### Stage 3: Segment

- Converts word timestamps into broadcast-style Korean subtitles
- Splits on line length (max 2 lines × 21 chars), sentence ends, pauses, and max duration (7 s)
- Adjusts timing for reading speed and min gaps between cues
- Writes `<basename>.ko.srt`

**No API key needed.**

### Stage 4: Translate

- Reads `<basename>.ko.srt` (or legacy `ko.srt`), sends Korean text to Gemini (default) or Ollama in batches
- Preserves cue count, timestamps, and line breaks exactly
- Re-wraps translated text to line-length limits
- Writes `<basename>.zh.srt` and/or `<basename>.en.srt`

**Requires `GEMINI_API_KEY`** (or a running Ollama instance).

### Stage 5: Mux

- Combines `source.mkv` + subtitle files into one file
- **No video re-encode** — copy only, finishes in seconds
- Track order is always: Korean → Chinese → English
- Output: `<workdir>/<basename>.mkv` (everything in one folder)
- Deletes `source.mkv` after mux to avoid two full-video copies (use `--keep-source` to retain it)

---

## Prerequisites

Install external tools via Homebrew:

```bash
brew install yt-dlp ffmpeg
```

Optional `--asr local` fallback if mlx-whisper is unavailable:

```bash
brew install whisper-cpp
mkdir -p ~/.cache/whisper
curl -L -o ~/.cache/whisper/ggml-large-v3.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin
export WHISPER_CPP_MODEL=~/.cache/whisper/ggml-large-v3.bin
pip install -e ".[vad]"   # Silero VAD before whisper.cpp (mlx users get it from [mlx])
```

## Install

```bash
pip install -e ".[gemini]"
```

To also have local Whisper available via `--asr local` (`[mlx]` includes `numpy` and `onnxruntime` for Silero VAD; without them ksub warns and transcribes the full audio):

```bash
pip install -e ".[gemini,mlx]"
```

For development (includes pytest):

```bash
pip install -e ".[dev,gemini,mlx]"
```

After install, `ksub` is available as a terminal command.

## Gemini API key

Transcription (by default) and translation use the Gemini API. Set your key:

```bash
export GEMINI_API_KEY="your-key-here"
```

Get a free key at [aistudio.google.com](https://aistudio.google.com).

## Local model files (disk usage)

With the default Gemini transcription, ksub needs no local model files. The Whisper model is used only by `--asr local` and is safe to delete; it is re-downloaded on the next `--asr local` run.

| File | Size | Used by | Remove with |
|------|------|---------|-------------|
| `~/.cache/huggingface/hub/models--mlx-community--whisper-large-v3-mlx/` | ~2.9 GB | `--asr local` (mlx-whisper) | `rm -rf ~/.cache/huggingface/hub/models--mlx-community--whisper-large-v3-mlx` |
| `~/.cache/whisper/ggml-large-v3.bin` (or `$WHISPER_CPP_MODEL`) | ~3 GB | `--asr local` whisper.cpp fallback, only if you installed it | `rm ~/.cache/whisper/ggml-large-v3.bin` |
| `~/.cache/ksub/silero_vad.onnx` (or `$KSUB_VAD_MODEL`) | 2 MB | VAD before `--asr local` | Not worth removing; re-downloaded automatically |

Other folders in `~/.cache/huggingface/hub/` (e.g. `whisper-large-v3-turbo`) are not used by ksub.

---

## Usage: YouTube URL

End-to-end (Korean + Chinese subtitles, MKV output):

```bash
ksub "https://www.youtube.com/watch?v=EXAMPLE"
```

English only:

```bash
ksub "https://www.youtube.com/watch?v=EXAMPLE" --langs en
```

Both Chinese and English:

```bash
ksub "https://www.youtube.com/watch?v=EXAMPLE" --langs en,zh
```

Korean subtitles only — no translation, no API key:

```bash
ksub "https://www.youtube.com/watch?v=EXAMPLE" --langs ""
```

Output MKV as MP4 instead:

```bash
ksub "https://www.youtube.com/watch?v=EXAMPLE" --mp4
```

Full pipeline without muxing (stops after translation):

```bash
ksub "https://www.youtube.com/watch?v=EXAMPLE" --no-mux
```

---

## Usage: Local MP4 (or any video file)

There is no `--input` flag in v1. Prepare a workdir manually, then skip the download stage.

### Step 1 — Create workdir and remux your file

The pipeline expects a file named `source.mkv` inside the workdir. Remux your MP4 without re-encoding:

```bash
mkdir -p ~/Videos/my_show
ffmpeg -i /path/to/your/video.mp4 -c copy ~/Videos/my_show/source.mkv
```

### Step 2 — Run the pipeline

```bash
ksub --skip-download --workdir ~/Videos/my_show --out ~/Videos
```

No YouTube URL needed. The pipeline will transcribe → segment → translate → mux automatically.

For MP4 output:

```bash
ksub --skip-download --workdir ~/Videos/my_show --out ~/Videos --mp4
```

### Step-by-step (local file)

```bash
ksub --transcribe-only --workdir ~/Videos/my_show
ksub --segment-only  --workdir ~/Videos/my_show
ksub --translate-only --workdir ~/Videos/my_show
ksub --mux-only      --workdir ~/Videos/my_show --out ~/Videos
```

### Already have a Korean SRT?

Put `source.mkv` and your `<basename>.ko.srt` in the workdir (legacy `ko.srt` is also accepted), then:

```bash
ksub --translate-only --workdir ~/Videos/my_show
ksub --mux-only --workdir ~/Videos/my_show --out ~/Videos
```

---

## Workdir layout

After a full run, the workdir looks like this:

```
<out>/<title>/
  <title>.mkv      ← final video (VLC-friendly name)
  <title>.ko.srt   ← Korean (VLC auto-loads alongside the .mkv)
  <title>.zh.srt   ← Chinese
  <title>.en.srt   ← English (if requested)
  audio.wav        ← intermediate (gitignored)
  words.json       ← intermediate
```

VLC matches external subs when the basename matches: `Episode.mkv` + `Episode.zh.srt`. Soft subs are also embedded in the `.mkv` for track switching.

`source.mkv` exists only until mux completes (deleted by default). After that, `<title>.mkv` stands in for it: re-running the same URL doesn't download again, and re-mux uses `<title>.mkv` as the video source.

---

## Stage flags

| Flag | Runs | Requires |
|------|------|----------|
| `--download-only` | Download video + extract audio | YouTube URL |
| `--transcribe-only` | ASR → `words.json` | `audio.wav` (or `source.mkv` to extract from) |
| `--segment-only` | `words.json` → `<basename>.ko.srt` | `words.json` |
| `--translate-only` | `<basename>.ko.srt` → `<basename>.zh.srt` / `<basename>.en.srt` | `<basename>.ko.srt` or legacy `ko.srt` |
| `--mux-only` | Combine video + SRTs | `source.mkv` or `<basename>.mkv`, basename-matched SRTs, `--workdir` |
| `--no-mux` | Full pipeline minus mux | YouTube URL (or `--skip-download`) |

Other useful flags:

| Flag | Effect |
|------|--------|
| `--force` | Re-run a stage even when output already exists |
| `--skip-download` | Skip `yt-dlp`; use the video already in the workdir (`source.mkv`, or `<basename>.mkv` after mux) |
| `--workdir <dir>` | Use an explicit work directory instead of auto-naming |
| `--out <dir>` | Output directory (default: current directory) |
| `--langs zh\|en\|en,zh\|""` | Target languages (`""` = skip translation) |
| `--mp4` | Output `<basename>.mp4` instead of `<basename>.mkv` |
| `--keep-source` | Keep `source.mkv` after mux (default: delete to save space) |
| `--engine-translate gemini\|ollama` | Override translation engine |
| `--no-vad` | Skip Silero VAD before local Whisper; transcribe the full audio (Gemini never uses VAD) |
| `--asr gemini\|local` | Speech recognition engine: Gemini cloud transcription (default) or local Whisper |

Stages are **idempotent** — if output already exists, the stage is skipped unless `--force` is passed. Mux also re-runs when a subtitle file is newer than the muxed video, so editing an SRT or adding a language (`--langs zh,en` on a finished workdir) is picked up without `--force`.

---

## Edit workflow

1. Run the full pipeline once.
2. Open `<basename>.ko.srt` or `<basename>.zh.srt` in any text editor and fix lines.
3. Re-mux to bake changes into the video (mux notices the edited SRT, no `--force` needed):

```bash
ksub --mux-only --workdir <path/to/workdir> --out <output-dir>
```

To re-generate subtitles from scratch (e.g. after fixing ASR):

```bash
ksub --segment-only --workdir <dir> --force
ksub --translate-only --workdir <dir> --force
ksub --mux-only --workdir <dir> --force
```

---

## Warnings during a run

Warnings on stderr are **not errors** — the pipeline still completes.

| Warning | Meaning |
|---------|---------|
| `cue(s) exceed reading speed` | Fast dialogue with no gap before the next cue; display time can't be extended further. Spot-check those lines in VLC. |
| `translated cue(s) exceed reading speed` | Chinese text is longer than Korean and hits the same gap limit. |
| `long token (N chars): ...` | Whisper merged words without a space. Safe to fix manually in `<basename>.ko.srt`. |
| `couldn't read chrome cookies; retrying without them` | yt-dlp couldn't open Chrome's cookie store (macOS privacy prompt declined, or Chrome profile missing). The download continues without cookies; set `KSUB_COOKIES_BROWSER` to another browser if YouTube asks you to sign in. |

Variety shows and rapid banter trigger more of these. Hand-edit the flagged cues if any feel too fast on screen.

## Errors and fixes

Every stage skips work whose output already exists, so after fixing the cause just re-run the same command; it resumes at the failed stage (add `--force` to redo a finished one).

| Error | Cause and fix |
|-------|---------------|
| `GEMINI_API_KEY is not set` | Export the key (see above), or pass `--asr local` and `--langs ""` to avoid Gemini entirely. |
| `Gemini ASR chunk N/M failed: ...` | The Gemini transcription request was rejected. Transient failures (429, 5xx, timeouts) are retried automatically with exponential backoff and jitter, up to `API_MAX_RETRIES` attempts (default 6, about 2 minutes of waiting); other errors fail at once. The line after it names the likely cause: 400/401 bad key, 403 key restrictions or billing, 404 model renamed (update `GEMINI_ASR_MODEL` in `ksub/config.py`), 429 quota. Or pass `--asr local`. |
| `Gemini returned no word timestamps` | The API answered but without `word_info` annotations, most likely a response-format change. Fix the parser in `adapt_gemini_interaction()` (`ksub/gemini_asr.py`), or use `--asr local` meanwhile. |
| `translation of cue N failed: ...` / `translation JSON parse failed` | The model kept returning unusable output even for that single cue (a batch that fails is first split in half, down to single cues). Re-run `--translate-only`; if it keeps failing on the same cue, edit that line in `<basename>.ko.srt` or switch engine with `--engine-translate`. |
| `no ASR engine available` | Only with `--asr local`: install `pip install -e ".[mlx]"` (or whisper.cpp, see Prerequisites). |
| `failed to fetch title` / `Download failed` mentioning "Sign in to confirm you're not a bot" | YouTube wants cookies. Let your terminal read Chrome's data (allow the macOS "access data from other apps" prompt, or enable it under System Settings → Privacy & Security → Full Disk Access; allow the Keychain "Chrome Safe Storage" prompt), or set `KSUB_COOKIES_BROWSER` to a browser that is signed in to YouTube. |
| `failed to download Silero VAD model` | No network to GitHub. Set `KSUB_VAD_MODEL` to a local `silero_vad.onnx`, or pass `--no-vad`. |

---

## Playback on Samsung Android

**Samsung's stock player and Google Photos ignore muxed soft subs — use VLC or MX Player.**

VLC for Android and MX Player handle MKV with embedded SRT tracks and show a subtitle-track selector. Same-named `.srt` files in the same folder also work in VLC/MX without muxing.

---

## Quick reference

| I want to… | Command |
|------------|---------|
| Subtitle a YouTube video | `ksub "<URL>"` |
| Subtitle a local MP4 | Remux to `source.mkv`, then `ksub --skip-download --workdir <dir>` |
| Add English instead of Chinese | `ksub "<URL>" --langs en` |
| Korean only, no API key | `ksub "<URL>" --langs "" --asr local` |
| Re-mux after editing SRTs | `ksub --mux-only --workdir <dir>` |
| Translate an existing Korean SRT | Put `<basename>.ko.srt` or legacy `ko.srt` in the workdir, then `ksub --translate-only --workdir <dir>` |
| Re-run one stage | Add `--force` to that stage's flag |
