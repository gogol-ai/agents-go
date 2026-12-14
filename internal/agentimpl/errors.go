package agentimpl

import (
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/runinfo"
)

// ErrFinalOutputType reports that [FinalOutputAs] was asked for a type
// other than the dynamic type of [Result.FinalOutputValue], or was
// given a nil result.
var ErrFinalOutputType = errors.New("final output type mismatch")

// ErrToolUseBehavior reports a [ToolsToFinalOutput] function that returned
// an error or panicked. The concrete error is a [*ToolUseBehaviorError]. It
// fails the execution; in a nested AgentTool execution it is an ordinary
// nested failure handled by the runner.ToolErrorPolicy.
var ErrToolUseBehavior = errors.New("tool use behavior failed")

type ToolUseBehaviorError struct {
	// AgentID identifies the Agent whose behavior failed.
	AgentID runinfo.AgentID
	// Err is the error the function returned, or nil after a recovered
	// panic.
	Err error
}

// Error implements error.
func (e *ToolUseBehaviorError) Error() string {
	msg := fmt.Sprintf("agents: %s: agent %q", ErrToolUseBehavior, errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError))
	return msg + errfmt.CauseSuffix(e.Err, "function panicked")
}

// Unwrap returns [ErrToolUseBehavior] and the cause.
func (e *ToolUseBehaviorError) Unwrap() []error {
	return errfmt.WithCause(ErrToolUseBehavior, e.Err)
}

// ErrInstructionsFailed reports an [InstructionsFunc] that returned an error
// or panicked. The concrete error is an [*InstructionsError]. It fails the
// execution before its turn is charged; in a nested AgentTool execution it
// is an ordinary nested failure handled by the runner.ToolErrorPolicy.
var ErrInstructionsFailed = errors.New("instructions function failed")

type InstructionsError struct {
	// AgentID identifies the Agent whose instructions failed.
	AgentID runinfo.AgentID
	// Err is the error the function returned, or nil after a recovered
	// panic.
	Err error
}

// Error implements error.
func (e *InstructionsError) Error() string {
	msg := fmt.Sprintf("agents: %s: agent %q", ErrInstructionsFailed, errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError))
	return msg + errfmt.CauseSuffix(e.Err, "function panicked")
}

// Unwrap returns [ErrInstructionsFailed] and the cause.
func (e *InstructionsError) Unwrap() []error {
	return errfmt.WithCause(ErrInstructionsFailed, e.Err)
}

// ErrAgentToolOutputFailed reports an [AgentToolOutputExtractor] that
// returned an error or panicked. The concrete error is an
// [*AgentToolOutputError]. The Runner wraps it with runner.ErrAgentToolFailed and
// handles it as an AgentTool failure under the runner.ToolErrorPolicy.
var ErrAgentToolOutputFailed = errors.New("agent tool output extraction failed")

type AgentToolOutputError struct {
	// Tool is the AgentTool's model-visible name.
	Tool string
	// CallID is the ID of the AgentTool call.
	CallID string
	// Err is the error the extractor returned, or nil after a recovered
	// panic.
	Err error
}

// Error implements error.
func (e *AgentToolOutputError) Error() string {
	msg := fmt.Sprintf("agents: %s: agent tool %q (call %q)", ErrAgentToolOutputFailed,
		errfmt.Truncate(e.Tool, errfmt.MaxKindInError), errfmt.Truncate(e.CallID, errfmt.MaxKindInError))
	return msg + errfmt.CauseSuffix(e.Err, "extractor panicked")
}

// Unwrap returns [ErrAgentToolOutputFailed] and the cause.
func (e *AgentToolOutputError) Unwrap() []error {
	return errfmt.WithCause(ErrAgentToolOutputFailed, e.Err)
}

// ErrHandoffFailed reports a handoff callback or input filter that returned
// an error or panicked, or a filter result that breaks the history rules.
// The concrete error is a [*HandoffError]. In a nested AgentTool execution
// it is an ordinary nested failure handled by the runner.ToolErrorPolicy.
var ErrHandoffFailed = errors.New("handoff failed")

type HandoffStage string

// Handoff stages reported by [HandoffError].
const (
	// HandoffStageCallback is the handoff's callback, which runs before the
	// transfer is recorded.
	HandoffStageCallback HandoffStage = "callback"
	// HandoffStageInputFilter is the handoff's input filter, which runs
	// after the transfer and the OnHandoff hooks.
	HandoffStageInputFilter HandoffStage = "input_filter"
)

type HandoffError struct {
	// AgentID identifies the Agent handing off.
	AgentID runinfo.AgentID
	// Handoff is the handoff's model-visible name.
	Handoff string
	// Stage is the part of the handoff that failed.
	Stage HandoffStage
	// Err is the error the function returned, the history-rule violation of
	// a filter's result, or nil after a recovered panic.
	Err error
}

// Error implements error.
func (e *HandoffError) Error() string {
	msg := fmt.Sprintf("agents: %s: agent %q, handoff %q, %s", ErrHandoffFailed,
		errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError), errfmt.Truncate(e.Handoff, errfmt.MaxKindInError), e.Stage)
	return msg + errfmt.CauseSuffix(e.Err, "function panicked")
}

// Unwrap returns [ErrHandoffFailed] and the cause.
func (e *HandoffError) Unwrap() []error {
	return errfmt.WithCause(ErrHandoffFailed, e.Err)
}

var (
	// ErrInvalid reports a missing, zero-value, or misconfigured Agent.
	ErrInvalid = errors.New("invalid agent")

	// ErrInvalidHandoff reports a handoff that cannot be performed: the model
	// called a handoff with arguments other than an empty JSON object, or a
	// handoff reachable from the Run's starting Agent targets a [Ref]
	// that is not bound to an Agent.
	ErrInvalidHandoff = errors.New("invalid handoff")

	// ErrAmbiguousHandoff reports a model response that requested more than
	// one handoff, or a handoff together with function tool calls. The
	// response is rejected before any tool runs or control is transferred.
	ErrAmbiguousHandoff = errors.New("ambiguous handoff")

	// ErrInvalidAgentTool reports an invalid [AgentTool] definition (no
	// target, an invalid or underivable name, an empty description, or a nil
	// option), or an AgentTool reachable from a Run's starting Agent whose
	// [Ref] target is not bound when the Run starts.
	ErrInvalidAgentTool = errors.New("invalid agent tool")
)
