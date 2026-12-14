package hooks

import "context"

// Hooks is a set of optional lifecycle callbacks that observe a Run. Register
// it on a Runner with `runner.WithRunHooks` to observe every Agent of every
// Run, or on an Agent with `agent.WithHooks` to observe only events
// concerning that Agent. A nil field is skipped.
//
// Hooks are observe-only. Every callback runs synchronously on the goroutine
// executing the Run, never concurrently with another callback or guardrail of
// the same Run, and receives the Run's context. Requests, responses, calls, and
// results in the Info values are independent copies: changing them does not
// affect the Run or other callbacks: each callback gets its own copy, made only
// when a callback for that event is registered.
//
// For each event, Runner hooks are invoked before the concerned Agent's hooks,
// each in registration order. A callback that returns an error or panics fails
// the Run with a [*Error] matching [ErrFailed]; no further callback is invoked
// for that event and the operation it precedes does not run. This holds in
// nested AgentTool executions too, regardless of the
// `runner.ToolErrorPolicy`. A context that is done when a callback returns
// fails the Run with the context error instead. Hooks consume no turns, tool
// calls, or depth.
//
// Callbacks registered on a Runner or Agent shared by concurrent Runs are
// invoked concurrently by those Runs and must be safe for that.
//
// Application API. Zero value: usable, and observes nothing. Concurrency:
// conditionally safe. A Hooks value is plain data and is copied by value, so
// registering it, with `runner.WithRunHooks`, `runner.AddRunHooks`, or
// `agent.WithHooks`, shares nothing with the caller's variable; the
// callbacks it holds are shared and are called concurrently by concurrent Runs.
// Ownership of callback arguments: the context is the Run's and ends with the
// Run; the Info value, and everything reachable from it (requests, responses,
// calls, results, decoded values), belongs to that callback alone and may be
// kept and changed after the callback returns, with no effect on the Run. The
// one exception is GuardrailInfo.Err, the Run's own error value, which must not
// be modified. The callbacks are the application's to bound: the SDK waits for a callback that
// ignores its context, and reports the context's error once it returns.
type Hooks struct {
	// OnAgentStart fires once per activation of an Agent within an
	// execution — the starting Agent, and the destination of each accepted
	// handoff — before that activation's first model invocation is
	// prepared, and after blocking input guardrails pass.
	OnAgentStart func(ctx context.Context, info AgentStartInfo) error
	// OnAgentEnd fires when an Agent's final answer is accepted: after
	// structured validation and output guardrails pass, and before the
	// final answer is recorded. It does not fire for an Agent that hands
	// off or whose execution fails.
	OnAgentEnd func(ctx context.Context, info AgentEndInfo) error
	// OnLLMStart fires for each model invocation after its turn is admitted
	// and before the provider is called.
	OnLLMStart func(ctx context.Context, info LLMStartInfo) error
	// OnLLMEnd fires only for a successful model response, after any
	// parallel input guardrails passed and before the response is
	// interpreted.
	OnLLMEnd func(ctx context.Context, info LLMEndInfo) error
	// OnToolStart fires immediately before a function tool or AgentTool
	// call executes, and only after the whole batch of the response was
	// validated and charged. Handoffs do not fire tool hooks. In a
	// concurrent batch (`runner.WithToolConcurrency`) it fires for every function
	// tool call, in call order, before any of their handlers starts.
	OnToolStart func(ctx context.Context, info ToolStartInfo) error
	// OnToolEnd fires once a call has a result, before the result is
	// recorded, including the generic error result of a failure reported to
	// the model. It does not fire when the call's failure fails the Run. In
	// a concurrent batch it fires for every call, in call order, after
	// every call has finished, and not at all if the batch fails the Run.
	OnToolEnd func(ctx context.Context, info ToolEndInfo) error
	// OnHandoff fires once per accepted handoff, after the transfer is
	// recorded and the current Agent changed, and before the destination
	// starts. Agent-level OnHandoff callbacks are the destination's.
	OnHandoff func(ctx context.Context, info HandoffInfo) error
	// OnGuardrail fires once for every guardrail that was evaluated —
	// input (blocking and parallel), output, tool input, and tool output
	// guardrails, the Runner's included — in evaluation order, with the
	// evaluation's timing and verdict. A guardrail evaluated on the Run's
	// goroutine is reported right after its evaluation; parallel input
	// guardrails are reported after their goroutine is joined, before the
	// model end hook. A guardrail that was not evaluated, such as one after
	// a tripwire, is not reported. When the guardrail itself failed the Run
	// (a tripwire or an error), the Run fails with the guardrail's error and
	// an error from this callback is dropped.
	OnGuardrail func(ctx context.Context, info GuardrailInfo) error
}
