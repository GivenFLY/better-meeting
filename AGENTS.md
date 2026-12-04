# better-meeting — agent guide

> This guide is always available as `bm agents` wherever better-meeting is installed.

better-meeting is a **pure extractor**: it pulls everything out of a meeting recording (timestamped speech transcript, on-screen text, key screenshots) into a self-contained folder. It contains **no LLM and never interprets** — *you* are the model that reads the extracted data and answers questions about the meeting ("talks to the video").

## Setup

Requires Python 3.12+ and `ffmpeg`/`ffprobe` on PATH.

```bash
uv tool install better-meeting   # global `bm` command
# in a clone: uv sync && uv run bm --help
# macOS: mlx-whisper + Vision OCR out of the box; add the [parakeet] extra for the optional Parakeet engine
# Linux/Windows: install the [faster] extra + tesseract-ocr, run with --ocr tesseract
# macOS 15+: add the [live] extra for `bm live`
```

## Extract (the main command)

```bash
bm extract meeting.mp4      # `bm meeting.mp4` works too
```

Output goes to `runs/<video-name>/` — **one folder per video, never shared**. Override the root with `--out-root DIR`, or pin an exact folder with `--out DIR`. A name collision or an older cache with no source recorded gets a separate folder with a short path hash. An exact folder must be empty or belong to this source path.

Stages are cached in that folder; re-running the same video is cheap and resumes where it stopped. `--force` redoes everything. `--only audio|transcribe|frames|ocr|bundle` stops early.

`extract` also accepts repeatable `-O key=value` — any Whisper option applied to every transcription pass (e.g. `-O initial_prompt="project terms"` to fix domain vocabulary). Every stage records its parameters: changing `-O`, `--lang`, `--langs`, the ASR model, frame or OCR options re-runs only the affected stages — no `--force` needed.

What lands where:

```
runs/<name>/
├── audio.wav, transcript.json, keyframes.json, screen.json   # stage caches
├── *.meta.json                                               # parameters each cache was built with
├── pass_uk.json, pass_ru.json, pass_en.json                  # per-language ASR passes
├── thumbs/, frames/                                          # sampled + full frames
└── artifacts/                    <- THE DELIVERABLE, self-contained
    ├── timeline.md               # merged speech + new on-screen text + silences (main file);
    │                             #   header lists stats (duration, language shares)
    ├── transcript.md             # timestamped speech only
    └── screens/ + screens_index.md
```

**Your workflow after extract**: read `artifacts/timeline.md`, look at `screens/*.jpg` yourself if you are multimodal, and answer the user's questions with `[HH:MM:SS]` timecode references. Quote commands, paths, and identifiers exactly as they appear in the materials; if the answer is not in the materials, say so plainly instead of guessing.

## Languages

Meetings may be Ukrainian, Russian, English — or mixed within one recording.

- Default (`--lang auto`): transcribes the **whole recording once per language** in `--langs` (default `uk,ru,en`), then merges — each stretch of the timeline keeps the segments from the pass Whisper was most confident about. Survives per-sentence code-switching. Cost: one full pass per language; each pass cached separately.
- Known language: `--lang uk` → single pass, 3× faster.
- Narrow the candidates: `--langs uk,en`.
- Multilingual transcripts tag every line with `[uk]`/`[ru]`/`[en]`.
- Alternative engine (macOS, needs the `[parakeet]` extra): `--asr-backend parakeet` → NVIDIA Parakeet TDT v3, **one pass for all 25 supported languages** (uk/ru/en included), several times faster than three Whisper passes, punctuation built in. `--langs` is ignored, `-O` is rejected, `--lang` only labels segments; with `--lang auto` the `[uk]`/`[ru]`/`[en]` tags come from a script heuristic, not from the model — treat them as a hint, not ground truth. Works for `bm transcript` too.

## Point queries (drill into a moment)

All print **data to stdout, logs to stderr** — capture stdout programmatically. Timecodes accept `SS`, `MM:SS`, `HH:MM:SS` (same format as in `timeline.md`).

```bash
bm frame meeting.mp4 -t 12:40             # extract one frame; prints its path
bm ocr meeting.mp4 -t 12:40               # OCR a frame at a timecode; prints text
bm ocr path/to/screenshot.jpg             # OCR an existing image (--backend tesseract = second opinion)
bm transcript meeting.mp4 --from 10:00 --to 12:30 --lang en    # re-transcribe a range
bm transcript meeting.mp4 --from 10:00 --to 12:30 --lang uk \
    -O initial_prompt="project terms here" -O temperature=0.2 --json
```

`bm transcript` notes:
- `-O key=value` (repeatable) passes **any** option through to Whisper; values parse as JSON. `initial_prompt` with domain terms is the main lever against mangled names.
- Results cache by the full parameter set under `runs/<name>/transcripts_at/`; identical queries return instantly.
- If the video already went through `extract` with the same model/backend/`-O` options, the range is sliced from the pipeline's cache — no ASR run. Different options or `--force` give a genuinely fresh decode.
- `--json` gives raw segments; default is `[HH:MM:SS] [lang] text` lines.

## Live sessions

`bm live` (macOS 15+, `[live]` extra) captures a window and/or the microphone and prints the transcript while the meeting runs. It needs a person at the keyboard for the permissions and for Ctrl+C; as an agent you mostly read its results.

```bash
bm live --list-windows                                   # "application<TAB>title" lines on stdout
bm live --source app+mic --window zoom --name standup    # no questions asked
```

- `--list-windows` starts with one `Entire screen<TAB>display N (W×H)` line per display: `--window "display 1"` records the whole screen and all system audio instead of one window.
- The video is as large as the window ever was during the session; a window that was smaller for a while sits in the top left corner on black.
- Video options: `--fps N` (default 10), `--video-bitrate 2M` and `--scale 0.5` (both re-encode the saved video after the artifacts are built: the artifacts keep the captured quality, later point queries on the recording see the smaller picture).
- `--source app|app+mic|mic`: the window's application, the microphone, or both. Omitted options are asked on the terminal; without a terminal they are an error.
- Final lines go to stdout as `[MM:SS] [track] [lang] text`; the draft line and logs go to stderr. `[track]` appears only with two sources: `[app]` is the captured application (the other participants), `[mic]` is the microphone (the user).
- After Ctrl+C: `runs/<name>.mp4` is the recording (window video, one audio stream per source; `.m4a` with `--source mic`), and `runs/<name>/artifacts/` is the normal deliverable. `timeline.md` and `transcript.md` keep the `[app]`/`[mic]` tags.
- The transcript in the artifacts is the live one, cut at pauses. For a second opinion run a point query on the recording, or `bm extract runs/<name>.mp4 --force` for a full offline pass (it mixes the sources, so the track tags are gone).
- With speakers instead of headphones the microphone also hears the application. The live transcript drops microphone speech that is only that echo (a level comparison, not echo cancellation): a `[mic]` line spoken over the application can still contain the application's words, and the `mic` audio stream of the recording keeps the echo.

## Pitfalls

- **Low-resolution recording (≤480p)**: OCR is hopeless — run with `--ocr none`. Screenshots are still selected (evenly across screen changes); read them visually instead.
- **OCR confuses `l/1/I` and `0/O`**: before relying on an exact command/identifier from `timeline.md`, verify against the screenshot (`bm frame` + look, or `bm ocr --backend tesseract` to cross-check).
- Timeline lines are `[MM:SS] SPEECH: ...`, `[MM:SS] SCREEN (screenshot: screens/...):` followed by indented new on-screen lines, and silence markers `[silence Ns]`. Silences are neutral — do not assume what happened during them.
- A video with no audio track fails at the `audio` stage with a clear `[bm] error: ...` message (exit code 1) — that is expected, not a bug to fix.
- ASR models download from HuggingFace on first use (Whisper large-v3-turbo ≈ 1.6 GB, Parakeet TDT v3 ≈ 2.5 GB) — the first run needs network and time.

## Working on the codebase

- Layout: `better_meeting/cli.py` (entry + subcommands) → `pipeline.py` (stage glue + per-stage cache metadata) → one module per stage: `audio`, `asr/`, `frames`, `ocr/`, `bundle` (with `render` and `shots`); `utils.py` helpers. `live/` is `bm live`: `capture/` (providers, same layout as `asr/`), `segmenter` (cuts audio at pauses), `session` (the live loop), `recording` (muxes the recording and hands it to the pipeline).
- `asr/` and `ocr/` share one layout: `base.py` defines the interface (`AsrBackend` / `OcrBackend`), `registry.py` maps names to lazily imported implementations (both on the shared `better_meeting/registry.py`), `core.py` holds the provider-agnostic logic (multi-language merge, caching, OCR diffing), and `providers/` holds only the interchangeable implementations (`asr/providers/mlx_whisper.py`, `ocr/providers/vision.py`, ...). A new provider — local model or hosted API — is one file in `providers/` plus a registry entry; see CONTRIBUTING.md "Adding a provider". Hosted providers read API keys from environment variables only.
- Hard rules: no LLM calls inside the tool (extraction only); one output folder per video; point commands keep data on stdout / logs on stderr; every expensive stage caches, invalidates on parameter change, and respects `--force`.
- Style: English everywhere (code, docstrings, log messages, artifact labels); ruff for lint and formatting. Relative imports stay inside their own package (`.base`); anything from a parent package is absolute (`from better_meeting.utils import BmError`) — ruff enforces it. User-facing failures raise `BmError` (printed as `[bm] error: ...`), never `sys.exit` deep in the code.
- Verify with `uv run ruff check . && uv run ruff format --check . && uv run pytest`. Tests use fake providers from `tests/conftest.py` and never download models; CI runs them on Linux and macOS.
