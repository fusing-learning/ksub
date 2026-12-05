# Glossary

Domain terms used in ksub's code and docs.

**Workdir**: the folder holding one video's run, named after the video title. Its files are the pipeline's only state between stages. `ksub/workdir.py` owns their names, which stages are already done, and clean-up.

**Stage**: one step of the pipeline: download, transcribe, segment, translate, mux. A stage runs only when the Workdir says its output is missing (or `--force` is given). The CLI makes that call, not the stage.

**Source video**: `source.mkv`, as downloaded. It is deleted after mux, and from then on the muxed video stands in for it.

**Speech span**: a `(start, end)` stretch of audio that VAD judged to be speech, on the original audio timeline. Only the local Whisper adapters use them.

**ASR chunk**: one consecutive piece of the audio sent to Gemini in one request. Audio longer than `GEMINI_ASR_MAX_CHUNK_SECONDS` is cut at its quietest moment before the limit.

**Word**: one ASR word with start/end seconds on the original timeline. `words.json` is a list of them, cleaned and validated on every write and read.

**Transcriber**: an ASR engine behind one interface: `check()`, then `transcribe(wav, scratch_dir) → Transcript`. Adapters: `GeminiTranscriber` (sends the full audio in ASR chunks), `MlxWhisper` and `WhisperCpp` (both run VAD first and only transcribe speech spans; `vad=False` turns that off).

**Transcript**: what a Transcriber returns: words, plus a cost line for paid engines.

**Cue**: one subtitle entry: start, end, and up to two lines of text.

**Track**: all cues for one language, stored as `<basename>.<lang>.srt`. The source track is Korean (`ko`); translated tracks are `zh` and `en`.

**Cue layout**: the wrapping and timing rules every track follows (`ksub/layout.py`). Line length and reading speed come from the language's `Lang` profile. All tracks share the minimum and maximum duration and the gap between cues.

**Lang**: a language profile in `config.LANGS`: line length, reading speed, mux metadata, and the translation prompt.
