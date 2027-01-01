# DeskMate

A local-first personal assistant ecosystem.

## Applications

- Desktop: Tauri, React, TypeScript and Rust.
- Hardware: Linux and Rust.
- Phone: Flutter companion.
- Relay: encrypted synchronization transport.

## Shared components

Reusable Rust crates live in `crates/`.
Cross-platform contracts live in `contracts/`.
All automated tests live in `tests/`.

## Architecture

See `docs/architecture/ARCHITECTURE.md`.

### AI providers

The Rust AI engine exposes a provider-independent `ChatProvider` interface.
Desktop generation uses this interface rather than calling an inference
backend directly.

- **Ollama** is the currently implemented provider.
- Streaming responses use provider-neutral text and completion events.
- Generation metrics and provider errors use shared types.
- Stream delivery uses bounded buffering to apply backpressure.
- Dropping a generation stream cancels its underlying generation task.
- Desktop startup still uses Ollama-specific model preload and installed-model
  checks.

The cloud provider module is currently a placeholder. No cloud inference,
gateway, authentication, or cloud synchronization backend is implemented.

## Directory structure

`STRUCTURE.lock` defines the frozen architectural directory layout.
The Git pre-commit guard rejects directory additions, removals and renames.

## Running the desktop assistant (macOS)

Prerequisites: Xcode Command Line Tools, CMake, a current Rust toolchain
(edition 2024), Node 22.12 or newer, and Ollama. The first Cargo build downloads
native libraries, so it needs a network connection.

```sh
# from the repository root
(cd apps/desktop && npm ci && npm test && npm run build)
cargo test --workspace            # needs apps/desktop/dist, built above
ollama pull qwen3:1.7b            # skip if already pulled; Ollama must be running
(cd apps/desktop && npm run tauri dev)
```

Optimised build, which is the one to use when judging speed:

```sh
(cd apps/desktop && npm run tauri dev -- --release)
```

### Models

By default, models are read from `~/Developer/DeskMate-Assets`:

```
kws/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20/
vad/silero_vad.onnx
whisper/ggml-base.en-q5_1.bin
tts/vits-piper-en_US-lessac-medium/
```

| Variable | Effect |
| --- | --- |
| `DESKMATE_ASSETS_DIR` | Replaces the model root above |
| `DESKMATE_KWS_MODEL_DIR`, `DESKMATE_VAD_MODEL`, `DESKMATE_WHISPER_MODEL`, `DESKMATE_TTS_MODEL` | Override one model |
| `DESKMATE_MODEL` | Ollama model (default `qwen3:1.7b`) |
| `DESKMATE_END_SILENCE_MS` | Silence that ends your turn (default 1200, range 500 to 5000) |
| `DESKMATE_BARGE_IN=0` | Stops the wake phrase from interrupting a reply |
| `RUST_LOG=dm=debug` | More console detail |
| `NO_COLOR=1` | Plain console output |

### Voice behaviour

- Say "Hey Dots". You have 10 seconds to start speaking.
- Pauses shorter than the end silence stay in the same request. One request can
  run for up to 60 seconds.
- After a reply, DeskMate listens for a follow-up without the wake phrase.
- Saying "Hey Dots" during a reply, or pressing Stop, interrupts it. There is no
  echo cancellation, so with loud speakers use headphones or disable barge-in.
- Mic off stops the microphone. Quit appears while the mic is off or after an
  error; Ctrl+C in the terminal also quits.

Conversation text is never written to the console.

### Optional model tests

These are ignored by default. Run them one at a time from the repository root:

```sh
export A="$HOME/Developer/DeskMate-Assets"
export DESKMATE_VAD_MODEL="$A/vad/silero_vad.onnx"
export DESKMATE_TTS_MODEL="$A/tts/vits-piper-en_US-lessac-medium"
export DESKMATE_KWS_MODEL_DIR="$A/kws/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"

cargo test -p deskmate-voice-engine stays_one_turn -- --ignored
cargo test -p deskmate-voice-engine loads_local_keyword_model -- --ignored
cargo test -p deskmate-voice-engine synthesizes_speech_to_wav -- --ignored
cargo test -p deskmate-voice-engine speaks_through_default_output_device -- --ignored
cargo test -p deskmate-voice-engine test_live_speech_detection -- --ignored --nocapture
```

### Not implemented

Reminders, tasks, notes, timers and alarms have no code yet. `tool-engine` and
`data-layer` are empty placeholders.
