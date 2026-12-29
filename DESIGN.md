# wtf — design record

Local dictation app: press hotkey, speak, press again, transcript is pasted into
the focused application. Personal tool for one machine: Linux, KDE Plasma 6,
Wayland. Stack: Rust, Tauri 2, whisper.cpp (whisper-rs), Svelte 5 + Vite, Nord.

## Product

- System-wide dictation (superwhisper-style). Core loop:
  hotkey -> record -> transcribe -> paste immediately (no preview step).
- Settings + history UI in one window with tabs.
- File transcription / live captions: out of scope for v1.
- LLM post-processing (llama.cpp): not in MVP. Architectural seam only
  (transcript pipeline step between whisper and paste); wire `llama-cpp-2`
  later without restructuring.

## Pipeline

| Stage    | Choice | Notes |
|----------|--------|-------|
| Hotkey   | xdg-desktop-portal GlobalShortcuts via `ashpd` (feature `global_shortcuts`) | Plasma 6 native binding dialog; press-to-toggle |
| Capture  | `cpal` in-process, default input device | resample to 16 kHz mono f32; risk: pipewire-alsa default routing — smoke test early |
| ASR      | whisper (`whisper-rs`) + GigaAM (`ort`/ONNX Runtime), see "Engines" | whisper: features `cuda` + `vulkan` both enabled; runtime device pick via `WhisperContextParameters::gpu_device` (verified: whisper.cpp enumerates all registered GPU backends, whisper-rs passes the field through). GigaAM: CPU EP only. |
| Paste    | clipboard + simulated Ctrl+V (`wl-copy`/`wl-paste` + `ydotool`), restore previous clipboard | works everywhere Ctrl+V works |
| History  | SQLite (`rusqlite`, bundled), text + language + timestamp, kept forever | audio not stored |

## Engines

Two ASR engines behind one seam (`asr::Transcriber`):

- Routing: the `engine` setting (Whisper / GigaAM), separate
  from the language. GigaAM knows Russian and English and ignores the language;
  without its model -> whisper + a one-time-per-session desktop
  notification suggesting the download. (Before the `engine`
  setting the language selector doubled as the engine switch with two
  Russian rows; settings files from then are migrated on load.)
- GigaAM model: `gigaam-v4-e2e-rnnt` from HF `istupakov/gigaam-v4-onnx`,
  revision pinned in code (`models::GIGAAM_REVISION`). Catalog: fp32
  (recommended) and int8 (compact). One directory per entry under
  `~/.local/share/wtf/models/gigaam/` (encoder, decoder, joint, vocab).
- Why v4 RNN-T: Russian dictation full of English technical terms. Share of
  terms written correctly in Latin script, 14 synthesized phrases in 3
  voices: v4 RNN-T fp32 77%, int8 75%, v4 CTC 61% (mixes both alphabets
  inside a word), v3 CTC 7%; whisper large-v3 35-82% depending on whether
  its prompt lists the terms.
  GigaAM takes no vocabulary or prompt.
- GigaAM internals (`gigaam.rs`): vendored log-mel preprocessor graph (from
  the onnx-asr wheel, MIT; v4 needs its own, v3's differs) run as-is via
  `ort`; RNN-T greedy decode over the e2e head (fp32 verified identical to
  `onnx_asr.recognize`; int8 depends on the onnxruntime build). The model
  reports no language: History gets "ru" for any Cyrillic in the
  transcript, else "en".
- Long recordings (GigaAM path only): above 30 s split with Silero VAD
  (`vad.rs`; vendored, MIT) into speech islands, each capped at 30 s, the
  fragment length of GigaAM's own long-form pipeline. Whisper takes a
  recording whole.
- Qwen3-ASR (0.6B / 1.7B) was an engine once and is removed: on the terms
  test above 1.7B scored 29%, 42% with a vocabulary, whisper covers the other
  languages, and it needed a downloaded llama.cpp server as a child process
  (its ggml cannot be linked in next to whisper.cpp's). Settings files that
  name it load with whisper.
- All engines stay cached in app state once loaded (no eviction on
  engine switch); `unload_model` drops everything.
- Prompts: GigaAM ignores `initial_prompt`; the Prompts tab
  carries a static banner saying prompts apply to whisper only.
- Replacements (`pipeline::apply_replacements`, setting `replacements`): a
  word and the variants engines write for it, swapped in the transcript
  before history and paste. Covers names no engine knows (`chezmoi`),
  including on GigaAM, which takes no vocabulary. Exact whole-word variants
  rather than fuzzy matching: one word came out as "Чез мои", "Shemois" and
  "Shemua", too far apart for a distance threshold that spares real words.
- CPU only for GigaAM — final: GPU rejected (CPU latency already sits
  below the dictation perceptibility threshold; a GPU session would only
  add resident VRAM and an `ort` `rocm`/`webgpu` build). `ort` is pinned
  `=2.0.0-rc.13` and fetches prebuilt libonnxruntime at build time
  (`download-binaries`).

## UX

- Recording indicator: small floating always-on-top window, centered
  horizontally, initial position 20% from bottom, draggable, remembers
  position; shows signal level, language, status.
- Languages: multilingual models, manual selection + `auto` mode
  (whisper language detection). Switch via a global "cycle languages"
  hotkey through the same portal.
- Errors: failures raise a desktop notification (portal) + red indicator
  flash; history stores only successful transcriptions.
- Speech-to-English translation (`task=translate`): not in MVP.

## Models

- First run: picker (tiny ... large-v3-turbo), download to
  `~/.local/share/wtf/models`. Default recommendation: `large-v3-turbo` q5_0.
- GigaAM models: separate catalog, `~/.local/share/wtf/models/gigaam/` (see
  "Engines").
- Manual path override in settings (whisper only).
- Update check (Settings button): sha256 of each installed model vs the HF
  tree API (`lfs.oid`) — whisper against `main`, GigaAM against its
  pinned revision; a mismatch means "re-download".

## App identity

- Working name `wtf`. `src-tauri/src/app_id.rs` is the single source of truth
  for the app id and data/config paths, so a later rename is one change +
  a one-time data-directory migration.
- Tauri identifier: `htol.wtf`.

## Launch / install

- systemd user unit (`assets/app-wtf.service`), installed by `make install` to
  `~/.config/systemd/user/`, enabled by `make enable`.
- Makefile-driven (no ad-hoc scripts). No bundling (no AppImage/deb);
  binary goes to `~/.local/bin`.

## Known risks / to verify early

1. Dual-backend link (cuda + vulkan in one binary) compiles on paper; the
   `make smoke` build confirms or refutes it. Fallback: separate feature
   profiles per backend.
2. Always-on-top overlay window on Wayland via GTK — prototype in week one.
3. cpal default-device routing under PipeWire — smoke test in week one.
4. `ydotool` needs `ydotoold` running; clipboard restore can race with
   clipboard managers (mitigated by a short delay, see `inject.rs`).
