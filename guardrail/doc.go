// Package guardrail declares the contracts of Agent guardrails: input
// guardrails ([Input], built with [NewInput]) and output guardrails
// ([Output], built with [OutputOf]), the data they receive ([InputData],
// [OutputData]), the [Result] they return, the [Outcome] and [Report] a Run
// records for those that passed, the guardrail [Kind], and the errors of the
// whole guardrail family: [ErrInvalid], the tripwire sentinels with
// [TripwireError], and [ErrFailed] with [Error]. Tool guardrails are
// declared by package tool and report through the same errors.
// Ready-made text checks and their adapters live in
// [github.com/gogol-ai/agents-go/guardrail/checks].
//
// The package holds contracts only. Registering guardrails
// (`agent.WithInputGuardrails`, `agent.WithOutputGuardrails`,
// `runner.WithRunInputGuardrails`, `runner.WithRunOutputGuardrails`),
// checking that an output guardrail fits an Agent, scheduling blocking and
// parallel evaluation, decoding a fresh value for each output guardrail,
// recovering panics, reporting to hooks, and turning results into the Run's
// errors belong to the execution engine in package runner; what that
// evaluation guarantees is described below.
//
// # Evaluation in a Run
//
// Input guardrails check the new input of every execution their Agent starts
// (the Run input, or an AgentTool call's "input"; never Session history), once
// per execution and not again after a handoff. Output guardrails of the Agent
// that produces the final answer check it after any structured validation and
// before it is recorded. Guardrails of a group are evaluated one at a time in
// registration order, and the first tripwire stops the group. Guardrails
// consume no turns, and the SDK never retries them.
//
// Input guardrails are blocking by default: they finish before the first model
// invocation is admitted, so a rejected input reaches no model and consumes no
// turn. A parallel one ([WithParallel]) runs concurrently with the first model
// invocation; when failures coincide, cancellation of the Run's context wins,
// then the input tripwire, then a guardrail failure, then the model's own
// error.
//
// Inside an AgentTool, a tripwire or guardrail failure is a nested failure
// (runner.ErrAgentToolFailed) handled by the Runner's tool failure policy,
// never a successful result; shared limits stay fatal. In streaming Runs, raw
// model deltas are provisional and cannot be retracted, while item events are
// emitted only for content that passed its guardrails. A Run rejected by a
// guardrail writes nothing to its Session, not even the user input; side
// effects of tools that already ran are not rolled back.
//
// Runner guardrails (runner.WithRunInputGuardrails,
// runner.WithRunOutputGuardrails) apply to the root execution only, never
// inside an AgentTool. Input ones check the Run's input after the starting
// Agent's own (blocking ones with the blocking group, parallel ones with the
// parallel group); output ones check the final answer after the answering
// Agent's own, whichever Agent answers after handoffs. Their outcomes follow
// the Agent's in the Run's [Report].
//
// Tool input guardrails of the executable calls of a batch run first, in call
// order and registration order, on the Run's goroutine, before any tool start
// hook or handler of the batch: a tripwire stops the whole batch, and a
// rejected call neither runs nor fires tool hooks. Calls rejected by an
// approval decision skip guardrails; approved calls are checked after the
// resume. Tool output guardrails run only for a successful result, after the
// handler and before the tool end hook (for a concurrent batch, in call order
// after the join); a rejection replaces the result, but the handler's side
// effects stand. No goroutine is started for tool guardrails.
//
// Dependencies: guardrail imports items (for content parts) and run (for
// Agent descriptions), and never hooks, tool, output, agent, or runner.
//
// Application API.
package guardrail
