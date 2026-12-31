# DeskMate Architecture

Status: Architecture baseline — 1.0

## Platform decisions

- Desktop: Tauri + React + TypeScript + Rust.
- Hardware: Linux + Rust.
- Phone: Flutter companion only.
- Synchronization: encrypted relay-based delivery.
- Local persistence: independent SQLite database per assistant instance.
- Shared native foundation: Rust.
- AI: pluggable local inference providers.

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
