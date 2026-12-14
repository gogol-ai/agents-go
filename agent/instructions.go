package agent

import "github.com/gogol-ai/agents-go/internal/agentimpl"

// InstructionsInput is what an [InstructionsFunc] receives: the execution
// the model request belongs to. ExecutionInfo.Agent describes the Agent
// making the request. It is extension API, passed by value.
type InstructionsInput = agentimpl.InstructionsInput

// InstructionsFunc computes an Agent's instructions for one model request.
// It is called on the Run's goroutine with the Run's context, once for every
// model request of the Agent, before the turn is charged and before the LLM
// start hooks. An empty result means the request has no instructions. A
// returned error or a panic fails the execution with an
// [*InstructionsError] (errors.As). The function must honor ctx, and it must
// be safe for concurrent use when its Agent is shared by concurrent Runs.
// Cancellation of the Run takes precedence over the function's error.
//
// It is called in every turn, after a handoff to the Agent, and in nested
// AgentTool executions. Within a turn it runs after the Agent start hooks of a
// new activation and before the turn is charged, the LLM start hooks run, or
// the provider is called; the LLM start hooks and the provider see its result
// in [model.Request.Instructions]. It also runs for a turn that the turn limit
// then refuses, so it should be cheap or cache by itself. When it fails, the
// provider is not called. Resolved instructions are never recorded in history,
// a Session, or stream items.
type InstructionsFunc = agentimpl.InstructionsFunc

// WithInstructionsFunc sets a function that computes the Agent's
// instructions for every model request, for example from values carried in
// the context. It cannot be combined with [WithInstructions], given twice,
// or given nil; each fails [New] with [ErrInvalid]. fn is shared,
// not copied.
func WithInstructionsFunc(fn InstructionsFunc) Option {
	return agentimpl.WithInstructionsFunc(fn)
}
