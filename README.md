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

## Directory structure

`STRUCTURE.lock` defines the frozen architectural directory layout.
The Git pre-commit guard rejects directory additions, removals and renames.
