# ADR 0002: Provider-Independent AI Engine

- Status: Accepted
- Date: 2027-01-01

## Context

The desktop assistant previously depended directly on the Ollama client for
response generation. That coupled assistant orchestration to one inference
backend and made adding another provider require changes to desktop generation
logic.

The project needs a shared generation contract that can support different
inference backends without changing conversation handling, streaming
consumption, or the speech pipeline.

## Decision

Introduce a provider-independent interface in `crates/ai-engine`.

The interface defines:

- `ChatProvider` for asynchronous generation, health checks, and capability
  reporting.
- Provider-neutral chat messages, requests, generation options, and metrics.
- A normalized provider error type.
- A stream of text-delta and completion events.

Implement the Ollama adapter under `providers/ollama/`. Keep the existing
Ollama client API available for compatibility and backend-specific operations.

The desktop assistant receives an `Arc<dyn ChatProvider>` and uses it for
generation. Ollama-specific model preload and installed-model checks remain
backend-specific responsibilities.

Use bounded buffering for streamed events so a slow consumer applies
backpressure instead of silently losing generated tokens. Dropping the
provider stream must cancel the associated generation task.

## Implementation status

- Provider-neutral contracts: implemented.
- Normalized provider errors and generation metrics: implemented.
- Ollama provider adapter: implemented.
- Desktop provider injection and generation migration: implemented.
- Cloud provider: placeholder only; not implemented.
- Cloud gateway, authentication, and remote inference: not implemented.

## Consequences

- Desktop generation no longer needs to depend on Ollama-specific request and
  streaming types.
- Existing Ollama functionality remains available during the migration.
- New providers can be added behind the shared interface.
- Each new provider must correctly implement streaming, cancellation,
  health checks, error conversion, and metrics reporting.
- Provider integration must preserve the desktop event, history, turn, and
  speech contracts.
