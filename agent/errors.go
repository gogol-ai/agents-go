package agent

import "github.com/gogol-ai/agents-go/internal/agentimpl"

// ToolUseBehaviorError reports a [ToolsToFinalOutput] function that returned
// an error or panicked. It matches [ErrToolUseBehavior] and the returned
// error. A recovered panic's value is never included.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type ToolUseBehaviorError = agentimpl.ToolUseBehaviorError

// InstructionsError reports an [InstructionsFunc] that returned an error or
// panicked. It matches [ErrInstructionsFailed] and the returned error. It
// never includes instructions text or a recovered panic's value.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type InstructionsError = agentimpl.InstructionsError

// AgentToolOutputError reports an [AgentToolOutputExtractor] that returned
// an error or panicked. It matches [ErrAgentToolOutputFailed] and the
// returned error. It never includes a recovered panic's value.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type AgentToolOutputError = agentimpl.AgentToolOutputError

// HandoffStage names the part of a handoff that failed. It is an immutable
// string value.
type HandoffStage = agentimpl.HandoffStage

// HandoffError reports a failed handoff callback or input filter. It matches
// [ErrHandoffFailed] and the cause. It never includes item content or a
// recovered panic's value.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type HandoffError = agentimpl.HandoffError

const (
	// HandoffStageCallback is the handoff's callback, which runs before the
	// transfer is recorded.
	HandoffStageCallback = agentimpl.HandoffStageCallback
	// HandoffStageInputFilter is the handoff's input filter, which runs
	// after the transfer and the OnHandoff hooks.
	HandoffStageInputFilter = agentimpl.HandoffStageInputFilter
)

var (
	// ErrFinalOutputType reports that [FinalOutputAs] was asked for a type
	// other than the dynamic type of [Result.FinalOutputValue], or was
	// given a nil result.
	ErrFinalOutputType = agentimpl.ErrFinalOutputType

	// ErrToolUseBehavior reports a [ToolsToFinalOutput] function that returned
	// an error or panicked. The concrete error is a [*ToolUseBehaviorError]. It
	// fails the execution; in a nested AgentTool execution it is an ordinary
	// nested failure handled by the runner.ToolErrorPolicy.
	ErrToolUseBehavior = agentimpl.ErrToolUseBehavior

	// ErrInstructionsFailed reports an [InstructionsFunc] that returned an error
	// or panicked. The concrete error is an [*InstructionsError]. It fails the
	// execution before its turn is charged; in a nested AgentTool execution it
	// is an ordinary nested failure handled by the runner.ToolErrorPolicy.
	ErrInstructionsFailed = agentimpl.ErrInstructionsFailed

	// ErrAgentToolOutputFailed reports an [AgentToolOutputExtractor] that
	// returned an error or panicked. The concrete error is an
	// [*AgentToolOutputError]. The Runner wraps it with runner.ErrAgentToolFailed and
	// handles it as an AgentTool failure under the runner.ToolErrorPolicy.
	ErrAgentToolOutputFailed = agentimpl.ErrAgentToolOutputFailed

	// ErrHandoffFailed reports a handoff callback or input filter that returned
	// an error or panicked, or a filter result that breaks the history rules.
	// The concrete error is a [*HandoffError]. In a nested AgentTool execution
	// it is an ordinary nested failure handled by the runner.ToolErrorPolicy.
	ErrHandoffFailed = agentimpl.ErrHandoffFailed

	// ErrInvalid reports a missing, zero-value, or misconfigured Agent.
	ErrInvalid = agentimpl.ErrInvalid

	// ErrInvalidHandoff reports a handoff that cannot be performed: the model
	// called a handoff with arguments other than an empty JSON object, or a
	// handoff reachable from the Run's starting Agent targets a [Ref]
	// that is not bound to an Agent.
	ErrInvalidHandoff = agentimpl.ErrInvalidHandoff

	// ErrAmbiguousHandoff reports a model response that requested more than
	// one handoff, or a handoff together with function tool calls. The
	// response is rejected before any tool runs or control is transferred.
	ErrAmbiguousHandoff = agentimpl.ErrAmbiguousHandoff

	// ErrInvalidAgentTool reports an invalid [AgentTool] definition (no
	// target, an invalid or underivable name, an empty description, or a nil
	// option), or an AgentTool reachable from a Run's starting Agent whose
	// [Ref] target is not bound when the Run starts.
	ErrInvalidAgentTool = agentimpl.ErrInvalidAgentTool
)
