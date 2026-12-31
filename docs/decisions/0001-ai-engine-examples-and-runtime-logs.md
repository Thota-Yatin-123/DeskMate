# ADR 0001: AI Engine Examples and Runtime Logs

- Status: Accepted
- Date: 2026-12-31

## Context

The local AI engine needs maintained Cargo example targets for benchmarking
and model evaluation. Running evaluations also produces reports under the
repository-root `logs/` directory.

The structural guard validates repository directories against `STRUCTURE.lock`.
It must distinguish maintained source directories from generated runtime output.

## Decision

- Permit `crates/ai-engine/examples` as part of the repository architecture.
- Register that directory in `STRUCTURE.lock`.
- Keep runtime logs under the root `logs/` directory Git-ignored.
- Exclude the root `logs/` directory from structural validation.
- Continue enforcing the frozen structure for all other repository directories.

## Consequences

- AI engine benchmark and evaluation examples remain version-controlled source.
- Runtime evaluation reports remain local generated output.
- Unexpected directories elsewhere continue to block commits.
