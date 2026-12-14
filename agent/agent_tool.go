package agent

import (
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/tool"
)

// AgentTool exposes an Agent to another Agent's model as a callable tool.
// Create one with [NewAgentTool] or [NewAgentToolRef] and register it with
// [WithAgentTools]; the zero value is not valid.
//
// When the model calls an AgentTool, the Runner executes the target Agent in
// a nested execution of the same Run: the nested execution starts with the
// call's "input" text as its only user message (it never sees the caller's
// history), uses the target's model, instructions, tools, AgentTools, and
// handoffs, and its final answer becomes the tool result: a JSON string for
// a text Agent, or the validated JSON object itself when the Agent that
// finished the nested execution has an output type ([WithOutputType]). A
// nested answer that fails its output type is an runner.ErrAgentToolFailed
// handled by the Runner's runner.ToolErrorPolicy. An output extractor
// ([WithAgentToolOutputExtractor]) replaces that conversion with text
// computed from the nested execution's result. The calling Agent
// stays in control and continues afterwards; unlike a [Handoff], an
// AgentTool never transfers the Run.
//
// Each invocation has its own local model-turn limit (default 10, configured
// by [WithAgentToolMaxTurns]). Nested executions share the root Run's total
// turns, tool calls, and nesting depth limits; see runner.Runner.Run.
//
// An AgentTool is application API. Concurrency: conditionally safe. It is
// immutable and may be shared by several Agents and Runs, but its
// enablement function, output extractor, and guardrails are called by
// concurrent Runs concurrently and must be safe for that. It is not
// single-use and holds no resources. Its target Agent, or the Ref bound
// to it, is shared with the caller and immutable. A zero-value or nil
// *AgentTool is rejected by [WithAgentTools] with [ErrInvalid]; its
// Name and Description return empty strings, and its methods panic on nil.
//
// Name, Description, and Parameters describe the model-visible operation.
// Target returns the configured Agent, or nil while its Ref is unbound.
// TargetName returns the declared target name even before the Ref is bound.
type AgentTool = agentimpl.AgentTool

// AgentToolOption customizes an [AgentTool]. Options are applied once, in
// order, during construction and hold no state that applying them changes
// (immutable); a nil option fails construction with [ErrInvalidAgentTool].
type AgentToolOption = agentimpl.AgentToolOption

// NewAgentTool defines an AgentTool targeting target, an Agent that has
// already been constructed. Use [NewAgentToolRef] for an Agent constructed
// later, for example one that calls itself.
//
// By default the model-visible name is the snake_case form of the target's
// name (for example "Research Assistant" becomes "research_assistant"), and
// the description is "Delegate a task to the <name> agent and return its
// final answer.". Override them with [WithAgentToolName] and
// [WithAgentToolDescription]. Use [WithAgentToolMaxTurns] to set the local
// limit. Errors match [ErrInvalidAgentTool] with errors.Is: a nil target, a
// zero-value Agent, a nil option, and every invalid option. It does no I/O and
// takes no context.
func NewAgentTool(target *Agent, opts ...AgentToolOption) (*AgentTool, error) {
	return agentimpl.NewAgentTool(target, opts...)
}

// NewAgentToolRef defines an AgentTool targeting the Agent that ref is bound
// to. The target may be constructed after the AgentTool, even with the
// AgentTool registered on itself:
//
//	ref := agent.NewRef("Researcher")
//	research, _ := agent.NewAgentToolRef(ref)
//	researcher, _ := agent.New("Researcher", agent.WithModel("m"),
//		agent.WithRef(ref), agent.WithAgentTools(research))
//
// The target must be constructed (binding ref) before running: a Run fails
// with [ErrInvalidAgentTool], before calling the model, if any AgentTool
// reachable from its starting Agent refers to an unbound ref. Errors (a nil
// ref, a ref with an empty name, an invalid option) match
// [ErrInvalidAgentTool] with errors.Is. The ref is shared, not copied.
func NewAgentToolRef(ref *Ref, opts ...AgentToolOption) (*AgentTool, error) {
	return agentimpl.NewAgentToolRef(ref, opts...)
}

// WithAgentToolMaxTurns sets the local model-invocation limit of each
// invocation of this AgentTool. Without this option the Runner applies its
// runner.DefaultMaxTurns (10), not its own WithMaxTurns. Each invocation
// starts with a fresh counter. n must be positive; the last option wins.
//
// Handoffs within the nested execution keep its counter.
func WithAgentToolMaxTurns(n int) AgentToolOption {
	return agentimpl.WithAgentToolMaxTurns(n)
}

// WithAgentToolName sets the model-visible name, replacing the default
// snake_case form of the target's name. The name must match
// ^[a-zA-Z0-9_-]{1,64}$. If given more than once, the last value wins.
func WithAgentToolName(name string) AgentToolOption {
	return agentimpl.WithAgentToolName(name)
}

// WithAgentToolDescription sets the model-visible description, replacing the
// default. The text must not be empty or only whitespace. If given more than
// once, the last value wins.
func WithAgentToolDescription(text string) AgentToolOption {
	return agentimpl.WithAgentToolDescription(text)
}

// AgentToolOutputInput is what an [AgentToolOutputExtractor] receives. It is
// extension API. The extractor owns the value for the duration of the call:
// Call is a private copy and Result is the nested execution's own result,
// which the SDK does not read again after the extractor returns, so changing
// either affects neither the parent Run nor its result. The extractor may
// retain them.
type AgentToolOutputInput = agentimpl.AgentToolOutputInput

// AgentToolOutputExtractor computes an AgentTool's result from a nested
// execution that completed successfully. It must be safe for concurrent use
// when the AgentTool is shared by concurrent Runs, and should return
// promptly once ctx is cancelled. See
// [WithAgentToolOutputExtractor].
type AgentToolOutputExtractor = agentimpl.AgentToolOutputExtractor

// WithAgentToolOutputExtractor replaces the default conversion of the nested
// execution's final answer into the tool result. After each nested execution
// that completes successfully, fn receives the calling execution's
// information, a copy of the call, and the nested [Result], and returns
// the text that becomes the tool result. The text is used verbatim: it is
// not JSON-encoded again, so fn may return plain text, a JSON string, or a
// JSON object it marshaled itself. The tool output size limit still applies
// and exceeding it fails the Run with [tool.ErrLimitExceeded].
//
// fn runs synchronously on the goroutine executing the Run, with the Run's
// context, also in a concurrent tool batch, once per successful invocation, before the tool end hooks and the
// tool output event, which carry the extracted text. It does not run when
// the nested execution fails. An fn that returns an error or panics yields
// an [*AgentToolOutputError] matching [ErrAgentToolOutputFailed], handled as
// an AgentTool failure (runner.ErrAgentToolFailed) by the Runner's
// runner.ToolErrorPolicy; cancellation of the Run takes precedence.
//
// A nil fn, or the option given twice, fails construction with
// [ErrInvalidAgentTool].
func WithAgentToolOutputExtractor(fn AgentToolOutputExtractor) AgentToolOption {
	return agentimpl.WithAgentToolOutputExtractor(fn)
}

// WithAgentToolNeedsApproval makes calls to an AgentTool need approval when
// policy says so. The approval is for the call that starts the nested
// execution; tools inside that execution cannot have policies (see
// runner.ErrUnsupportedApproval). A nil policy, or the option given twice, fails
// construction with [ErrInvalidAgentTool].
func WithAgentToolNeedsApproval(policy tool.ApprovalPolicy) AgentToolOption {
	return agentimpl.WithAgentToolNeedsApproval(policy)
}

// WithAgentToolInputGuardrails registers tool input guardrails on an
// AgentTool. The slice and the guardrails are copied when the option is built, so
// the caller may modify them afterwards.
// Nil or invalid guardrails, duplicate names, and the option given twice fail
// construction with [ErrInvalidAgentTool].
func WithAgentToolInputGuardrails(guards ...*tool.InputGuardrail) AgentToolOption {
	return agentimpl.WithAgentToolInputGuardrails(guards...)
}

// WithAgentToolOutputGuardrails registers tool output guardrails on an
// AgentTool. They see the final text after any output extractor. Ownership
// and errors are as for [WithAgentToolInputGuardrails].
func WithAgentToolOutputGuardrails(guards ...*tool.OutputGuardrail) AgentToolOption {
	return agentimpl.WithAgentToolOutputGuardrails(guards...)
}
