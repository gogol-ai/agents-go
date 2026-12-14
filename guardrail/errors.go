package guardrail

import (
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/runinfo"
)

// Guardrail errors. They never wrap, and are never wrapped by, the provider,
// tool, budget, structured-output, or Session sentinels.
var (
	// ErrInvalid reports an invalid guardrail definition: a bad name, a nil
	// function, or a nil option. A Run also fails with it, before any I/O,
	// when a Runner output guardrail cannot receive the final value of an
	// Agent that can finish the Run (the starting Agent or a handoff
	// target), or when a reachable Agent has a guardrail of the same kind
	// and name as a Runner guardrail; a guardrail for any accepts every
	// Agent.
	ErrInvalid = errors.New("invalid guardrail")

	// ErrTripwire reports that a guardrail triggered its tripwire. The
	// concrete error is a [*TripwireError]; it also matches the sentinel of
	// its kind: [ErrInputTripwire], [ErrOutputTripwire],
	// [ErrToolInputTripwire] or [ErrToolOutputTripwire].
	ErrTripwire = errors.New("guardrail tripwire triggered")
	// ErrInputTripwire reports a triggered input guardrail.
	ErrInputTripwire = fmt.Errorf("input %w", ErrTripwire)
	// ErrOutputTripwire reports a triggered output guardrail.
	ErrOutputTripwire = fmt.Errorf("output %w", ErrTripwire)
	// ErrToolInputTripwire reports a triggered tool input guardrail.
	ErrToolInputTripwire = fmt.Errorf("tool input %w", ErrTripwire)
	// ErrToolOutputTripwire reports a triggered tool output guardrail.
	ErrToolOutputTripwire = fmt.Errorf("tool output %w", ErrTripwire)

	// ErrFailed reports a guardrail function that returned an error or
	// panicked. The concrete error is an [*Error]. It never matches the
	// tripwire sentinels.
	ErrFailed = errors.New("guardrail failed")
)

// TripwireError reports a triggered guardrail. It matches [ErrTripwire] and,
// by Kind, [ErrInputTripwire], [ErrOutputTripwire], [ErrToolInputTripwire]
// or [ErrToolOutputTripwire]. Its message names the guardrail and the Agent
// only; it never contains input, output, or Info.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. Info is
// the guardrail's value, shared and not copied. A nil pointer is not a valid
// error value.
type TripwireError struct {
	// Kind is the guardrail's kind.
	Kind Kind
	// Guardrail is the guardrail's name.
	Guardrail string
	// AgentID identifies the Agent the guardrail is registered on.
	AgentID runinfo.AgentID
	// Tool and CallID identify the call for tool guardrails; they are empty
	// for input and output guardrails of an Agent.
	Tool, CallID string
	// Info is the diagnostic information the guardrail returned, unchanged.
	Info any
}

// Error implements error.
func (e *TripwireError) Error() string {
	msg := fmt.Sprintf("agents: %s guardrail tripwire triggered: guardrail %q on agent %q",
		e.Kind, errfmt.Truncate(e.Guardrail, errfmt.MaxNameLen), errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError))
	msg += toolSuffix(e.Tool, e.CallID)
	return msg
}

// Is reports whether target is ErrTripwire or the sentinel of the error's
// kind.
func (e *TripwireError) Is(target error) bool {
	switch target {
	case ErrTripwire:
		return true
	case ErrInputTripwire:
		return e.Kind == KindInput
	case ErrOutputTripwire:
		return e.Kind == KindOutput
	case ErrToolInputTripwire:
		return e.Kind == KindToolInput
	case ErrToolOutputTripwire:
		return e.Kind == KindToolOutput
	}
	return false
}

// Error reports a guardrail function that returned an error or panicked. It
// matches [ErrFailed] and the returned error. A recovered panic's value is
// never included.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
//
// Error messages of guardrails, tripwire or failure, never contain input,
// output, or Info.
type Error struct {
	// Kind is the guardrail's kind.
	Kind Kind
	// Guardrail is the guardrail's name.
	Guardrail string
	// AgentID identifies the Agent the guardrail is registered on.
	AgentID runinfo.AgentID
	// Tool and CallID identify the call for tool guardrails.
	Tool, CallID string
	// Err is the error the guardrail returned, or a generic panic error.
	Err error
}

// Error implements error.
func (e *Error) Error() string {
	msg := fmt.Sprintf("agents: %s: %s guardrail %q on agent %q",
		ErrFailed, e.Kind, errfmt.Truncate(e.Guardrail, errfmt.MaxNameLen), errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError))
	msg += toolSuffix(e.Tool, e.CallID)
	return msg + errfmt.CauseSuffix(e.Err, "")
}

// Unwrap returns [ErrFailed] and the cause.
func (e *Error) Unwrap() []error {
	return errfmt.WithCause(ErrFailed, e.Err)
}

// toolSuffix names the call of a tool guardrail error; it is empty for
// input and output guardrails of an Agent.
func toolSuffix(fnTool, callID string) string {
	if fnTool == "" {
		return ""
	}
	return fmt.Sprintf(", tool %q (call %q)", errfmt.Truncate(fnTool, errfmt.MaxNameLen), errfmt.Truncate(callID, errfmt.MaxKindInError))
}
