# DeskMate Architecture

Status: Architecture baseline — 1.1

## Platform decisions

- Desktop: Tauri + React + TypeScript + Rust.
- Hardware: Linux + Rust.
- Phone: Flutter companion only.
- Synchronization: encrypted relay-based delivery.
- Local persistence: independent SQLite database per assistant instance.
- Shared native foundation: Rust.
- AI: provider-independent Rust interface with interchangeable inference backends.

## AI engine architecture

The shared Rust AI engine separates provider-independent generation contracts
from backend-specific inference implementations.

### Provider-independent contracts

`crates/ai-engine/src/` contains the shared contracts:

- `provider.rs`: `ChatProvider`, `ChatStream`, `ProviderEvent`,
  `ProviderCapabilities`, and the boxed asynchronous provider future.
- `types.rs`: provider-neutral chat messages, requests, generation options,
  and generation metrics.
- `error.rs`: normalized provider errors, including unavailable providers,
  missing models, rate limits, timeouts, cancellation, and protocol failures.

The provider interface supports asynchronous generation, streamed output,
health checks, and capability reporting.

### Provider implementations

- `providers/ollama/`: the implemented Ollama adapter. It translates
  provider-neutral requests into the existing Ollama client API and converts
  Ollama output, metrics, and errors into shared provider types.
- `providers/cloud/`: reserved placeholder. It does not currently implement
  cloud inference.

The existing Ollama client and its legacy API remain available. This preserves
Ollama-specific operations and existing callers while the new interface
provides a backend-independent generation path.

### Desktop integration

The Tauri desktop application constructs an `OllamaProvider` and injects it
into the assistant through `Arc<dyn ChatProvider>`.

The assistant uses the provider interface for response generation and
stream consumption. It retains the Ollama client for backend-specific startup
operations, including model preload and installed-model health checks.

Provider text events continue through the existing desktop event and speech
pipeline. Completion metrics are normalized before being logged or used by
the assistant. Cancellation is propagated by dropping the active generation
stream; the Ollama adapter aborts its underlying generation task when that
stream is dropped.

The integration preserves the existing conversation history, turn
cancellation, speech handoff, and frontend event contracts.

### Current implementation boundary

Ollama is the only implemented inference provider. The cloud module is
scaffolding only: there is no implemented cloud gateway, authentication,
remote inference provider, or cloud fallback. A future provider must implement
the shared interface and pass the relevant provider and desktop integration
tests before it is treated as supported.

## Device responsibilities

### Desktop
Full assistant, advanced local reasoning, computer-use agent,
voice processing and its own operational database.

### Hardware
Independent offline-capable assistant, lightweight inference,
voice interaction and its own operational database.

### Phone
Settings, preferences, pairing, device management and sync controls.
It does not run an independent assistant or own operational records.

### Relay
Authenticated encrypted synchronization transport.
It is not the assistant and is not the source of truth.

## Synchronization requirements

- Offline-first local changes.
- Reliable delivery, acknowledgements and retries.
- Idempotent message processing.
- Conflict detection preserving both versions.
- User-mediated conflict resolution.
- Tombstones for deletions.
- Device pairing, revocation and recovery.
- Versioned protocols and schema migrations.

## Resource profiles

The laptop may use larger local models and advanced agent workflows.
Hardware must minimize RAM, storage, background processes and power.
Simple commands should use deterministic execution instead of LLM inference.

## Rust AI engine examples

The AI engine may contain Cargo example targets under
`crates/ai-engine/examples` for local benchmarking and model evaluation.
These are maintained source files and are part of the frozen repository
structure.

## Generated runtime output

Runtime logs are written under the repository-root `logs/` directory.
They are generated output, are Git-ignored, and are excluded from structural
validation. They must not become architectural source directories.

## Frozen structure

See the repository-root `STRUCTURE.lock`.
Any architectural directory change requires an explicit architecture decision.
