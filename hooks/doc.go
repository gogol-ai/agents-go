// Package hooks defines the lifecycle callbacks that observe a Run: the
// [Hooks] set, the event values each callback receives, and the error that
// reports a failed callback.
//
// The package holds contracts only. Registering hooks (`runner.WithRunHooks`,
// `runner.AddRunHooks`, `agent.WithHooks`), dispatching events, calling
// callbacks, recovering their panics, copying requests and responses, and
// deciding when the Run fails belong to the execution engine in package
// runner.
//
// Hooks are observe-only and run synchronously on the goroutine executing the
// Run. See [Hooks] for ordering, ownership and concurrency.
//
// # Timing
//
// Guardrails evaluated on the Run's goroutine are reported right after they
// ran, so blocking input guardrails come before Agent start and output
// guardrails before Agent end. Copies are made per callback, so each callback
// on model events costs one copy of the history per turn. Hooks fire the same
// way with or without streaming and Sessions, and are neither stream events
// nor persisted.
//
// In a concurrent tool batch (runner.WithToolConcurrency), tool start fires
// for every function tool call before any of their handlers starts, so it
// means "scheduled" rather than "about to run", and for an AgentTool call
// immediately before its nested execution. A tool start error fails the Run
// before any handler of the batch has run.
//
// Dependencies: hooks imports guardrail (for the kind of a guardrail event),
// items, model, run and tool, and never agent or runner.
//
// Application API.
package hooks
