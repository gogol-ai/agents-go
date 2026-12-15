# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Before 1.0 the API may change between minor versions.

The repository holds two Go modules, versioned separately:
`github.com/gogol-ai/agents-go` (tags `vX.Y.Z`) and the OpenTelemetry adapter
`github.com/gogol-ai/agents-go/tracing/otel` (tags `tracing/otel/vX.Y.Z`).

## [Unreleased]

## [0.1.1] - 2026-12-15

### Fixed

- `mcp`: `StreamTransport.Request` and `Notify` with a context that is
  already done now always fail with `ctx.Err()` and send nothing. Before,
  they could still send the message and return the server's answer, so
  `Connect` with a canceled context could succeed.

## [tracing/otel 0.1.1] - 2026-12-14

### Security

- Require OpenTelemetry v1.48.0 (`otel`, `otel/sdk`, `otel/trace`), up from
  v1.40.0. Fixes GO-2026-6974 (attribute length limit bypass, reachable from
  the adapter), GO-2026-6975 and GO-2026-5506 (baggage parsing allocations).

## [0.1.0] - 2026-12-14

Initial public release.

### Core

- Provider-neutral agent loop (`runner`) with validated, immutable
  configuration (`agent`, `tool`, `model`).
- Typed function tools with JSON Schema validation, schema generation from Go
  types, timeouts, per-request enablement, and bounded concurrency.
- Structured, schema-validated final outputs (`output`).
- Handoffs, agents as tools, and tool use behaviors.
- Turn, tool-call, nesting-depth, and token budgets shared by the whole Run
  tree; usage summed across it.
- Streaming by `range` over an iterator, with no extra goroutines.
- Input, output, and tool guardrails (`guardrail`), and ready-made checks
  (`guardrail/checks`).
- Observe-only lifecycle hooks (`hooks`).
- Tool approvals and resumable Runs (`RunState`), with an optional atomic
  resume claim.
- Sessions with optimistic concurrency (`session`), and a contract test kit
  for your own implementations (`sessiontest`).
- Multimodal input, tool results with images and files, response chaining,
  hosted tools, annotations, and routing between providers
  (`model.MultiProvider`).
- Model retries by the Runner (`model.Retry`): without a policy,
  `model.DefaultRetry()` applies, 2 retries with backoff from 0.5 s to 8 s,
  for every provider whose errors report `Retryable() == true`; a zero
  `model.Retry` disables retrying.

### Integrations

- OpenAI Responses and Chat Completions providers (`openai`), including native
  tool forms and moderation.
- MCP client (`mcp`): stdio and Streamable HTTP transports; tools,
  prompts, resources, and a server manager.
- PostgreSQL and SQLite Sessions (`sqlsession`).
- Tracing as a span tree (`tracing`), exported to OpenTelemetry by the
  separate `tracing/otel` module.
- Local action tools for shell commands and applying patches (`localtools`).

What is not implemented is listed under "Current limitations" in the
documentation of package `runner`.

[Unreleased]: https://github.com/gogol-ai/agents-go/compare/v0.1.0...HEAD
[tracing/otel 0.1.1]: https://github.com/gogol-ai/agents-go/compare/tracing/otel/v0.1.0...tracing/otel/v0.1.1
[0.1.0]: https://github.com/gogol-ai/agents-go/releases/tag/v0.1.0
