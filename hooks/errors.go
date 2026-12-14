package hooks

import (
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/runinfo"
)

// ErrFailed reports a lifecycle hook callback that returned an error or
// panicked. The concrete error is a [*Error]. A hook failure always fails the
// Run, including inside a nested AgentTool execution, and is never subject to
// the `runner.ToolErrorPolicy`.
var ErrFailed = errors.New("hook failed")

// Name identifies a lifecycle hook event in an [Error]. It is an immutable
// string value.
type Name string

// Lifecycle hook events, one per [Hooks] field.
const (
	AgentStart Name = "agent_start"
	AgentEnd   Name = "agent_end"
	LLMStart   Name = "llm_start"
	LLMEnd     Name = "llm_end"
	ToolStart  Name = "tool_start"
	ToolEnd    Name = "tool_end"
	Handoff    Name = "handoff"
	Guardrail  Name = "guardrail"
)

// Error reports a lifecycle hook callback that returned an error or
// panicked. It matches [ErrFailed] and the returned error. A recovered
// panic's value is never included.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type Error struct {
	// Hook is the event whose callback failed.
	Hook Name
	// AgentID identifies the Agent the event concerns.
	AgentID runinfo.AgentID
	// Err is the error the callback returned, or nil after a recovered
	// panic.
	Err error
}

// Error implements error.
func (e *Error) Error() string {
	msg := fmt.Sprintf("agents: %s: %s hook for agent %q",
		ErrFailed, e.Hook, errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError))
	return msg + errfmt.CauseSuffix(e.Err, "hook panicked")
}

// Unwrap returns [ErrFailed] and the cause.
func (e *Error) Unwrap() []error {
	return errfmt.WithCause(ErrFailed, e.Err)
}
