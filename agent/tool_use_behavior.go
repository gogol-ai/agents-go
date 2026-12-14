package agent

import (
	"context"

	"github.com/gogol-ai/agents-go/internal/agentimpl"
)

// ToolUseBehavior decides what happens after a batch of an Agent's tool
// calls has run: whether the results go back to the model, or one of them
// becomes the execution's final output. Register one with
// [WithToolUseBehavior] and build it with [RunLLMAgain], [StopOnFirstTool],
// [StopAtTools], or [ToolsToFinalOutput]. The zero value is [RunLLMAgain].
//
// The whole batch always runs and every result is recorded before the
// behavior is consulted, so "first" means first in call order, also in a
// concurrent batch. A batch that fails the Run never reaches it, and a
// response that hands off runs no batch.
//
// A final output taken from a tool result is treated like a model's final
// answer: it is validated against the Agent's output type, checked by its
// output guardrails, reported to its Agent end hooks, and recorded as an
// assistant item without a provider ID. No further model call is made, so no
// turn is consumed, and [Result.LastResponseID] is empty.
//
// A ToolUseBehavior is application API. Concurrency: conditionally safe. The
// value is immutable and may be shared by any number of Agents, but the
// function of [ToolsToFinalOutput] is called by concurrent Runs concurrently
// and must be safe for that; the built-in behaviors have no such
// dependency. It is not single-use and holds no resources. The zero value is
// valid and equals [RunLLMAgain].
type ToolUseBehavior = agentimpl.ToolUseBehavior

// RunLLMAgain sends a batch's results to the model on the next turn. It is
// the default.
func RunLLMAgain() ToolUseBehavior {
	return agentimpl.RunLLMAgain()
}

// StopOnFirstTool ends the execution with the first result of each batch, in
// call order, that is not an error result (see [items.FunctionResult.IsError]).
// A batch whose results are all errors continues to the model.
//
// For an Agent without an output type, a tool output that is a JSON string
// becomes the final text decoded (a handler returning "Sunny" yields Sunny),
// and any other output stays as its JSON text. For an Agent with an output
// type, the output's JSON text is the final text and must satisfy the type.
func StopOnFirstTool() ToolUseBehavior {
	return agentimpl.StopOnFirstTool()
}

// StopAtTools ends the execution with the first result of each batch, in
// call order, of a call to one of the named tools that is not an error
// result. A batch that calls none of them continues to the model. Each name
// must be a function tool or AgentTool of the Agent; [New] rejects an
// empty list, empty or repeated names, and names it does not have, including
// handoff names (all with [ErrInvalid]). The final text follows the
// rules of [StopOnFirstTool]. The names are copied when StopAtTools is
// called, so the caller may modify its slice at once.
func StopAtTools(names ...string) ToolUseBehavior {
	return agentimpl.StopAtTools(names...)
}

// ToolsToFinalOutput consults fn once per batch, after all its results are
// recorded, on the goroutine running the Run, with the Run's context and
// independent copies of every call and result of the batch in call order,
// error results included. If fn returns a decision with Final set, its
// Output is the final text, exactly as given (for an Agent with an output
// type it must satisfy the type); otherwise the results go to the model.
//
// An error returned by fn, or a panic, fails the Run with a
// [*ToolUseBehaviorError]; cancellation of the Run takes precedence. fn
// consumes no turn, tool call, or depth, and must be safe for concurrent use
// when the Agent is shared by concurrent Runs. It must honor ctx. A nil fn is
// rejected by [New] with [ErrInvalid]. The copies are private to
// the call: changing them affects neither the recorded history nor the
// results of the Run.
func ToolsToFinalOutput(fn func(ctx context.Context, in ToolResultsInput) (ToolUseDecision, error)) ToolUseBehavior {
	return agentimpl.ToolsToFinalOutput(fn)
}

// ToolResultsInput is what a [ToolsToFinalOutput] function receives. It is
// extension API, owned by the function for the duration of the call (see
// [ToolsToFinalOutput]).
type ToolResultsInput = agentimpl.ToolResultsInput

// ToolCallResult pairs one call of a batch with its recorded result. It is
// extension API; in a [ToolResultsInput] its Call and Result are private
// copies, content parts included.
type ToolCallResult = agentimpl.ToolCallResult

// ToolUseDecision is the answer of a [ToolsToFinalOutput] function. It is
// extension API, returned by value; the zero value continues with the model.
type ToolUseDecision = agentimpl.ToolUseDecision

// WithToolUseBehavior sets what happens after a batch of the Agent's tool
// calls has run; see [ToolUseBehavior]. Without it, the results go to the
// model ([RunLLMAgain]). It applies to this Agent's own batches: after a
// handoff the destination's behavior applies, and in an AgentTool's nested
// execution the target's.
//
// Giving it more than once, an invalid [StopAtTools] list, and
// ToolsToFinalOutput(nil) fail [New] with [ErrInvalid]. A behavior on an
// Agent without tools is accepted and has no effect.
func WithToolUseBehavior(b ToolUseBehavior) Option {
	return agentimpl.WithToolUseBehavior(b)
}
