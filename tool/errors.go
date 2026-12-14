package tool

import (
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/jsonobject"
)

// ErrInvalidTool reports an invalid Function definition, such as a
// bad name, missing description or handler, an invalid schema, or an invalid
// option (including a bad guardrail list given to [WithInputGuardrails] or
// [WithOutputGuardrails]). Match it with [errors.Is]; the error has no fields.
var ErrInvalidTool = errors.New("invalid tool")

// ErrArguments reports tool arguments that are malformed, violate the
// tool's JSON Schema, or cannot be decoded into the handler's input type.
// The concrete error is a [*ArgumentsError], reachable with [errors.As]; the
// message never contains argument values. Match with [errors.Is], also through
// wrapping.
var ErrArguments = errors.New("invalid tool arguments")

// ErrExecution reports an error returned by a tool handler. The
// handler's error is wrapped and remains inspectable. [ErrTimeout] also
// matches it.
var ErrExecution = errors.New("tool execution failed")

// ErrResult reports a handler output that could not be serialized, or
// [Content] that is invalid. For a serialization failure the cause is wrapped
// too, so errors.Is and errors.As reach it.
var ErrResult = errors.New("invalid tool result")

// ErrLimitExceeded reports that a tool safety limit (calls per
// response, argument size, or output size) was exceeded: [Function.Prepare]
// returns it for arguments over [MaxArgumentsBytes], and an [Invocation] for
// output over [MaxOutputBytes].
var ErrLimitExceeded = errors.New("tool execution limit exceeded")

// ArgumentsReason classifies a [ArgumentsError]. It is immutable; a value
// other than the constants below is possible only by conversion and has a
// numeric String.
type ArgumentsReason uint8

const (
	// ArgumentsInvalidJSON means the arguments are not a single JSON object, or an
	// object in them repeats a key (compared after unescaping).
	ArgumentsInvalidJSON ArgumentsReason = ArgumentsReason(jsonobject.InvalidJSON)
	// ArgumentsSchemaViolation means the arguments violate the tool's JSON Schema.
	ArgumentsSchemaViolation ArgumentsReason = ArgumentsReason(jsonobject.SchemaViolation)
	// ArgumentsDecodeFailure means the schema-valid arguments could not be decoded
	// into the handler's Go input type.
	ArgumentsDecodeFailure ArgumentsReason = ArgumentsReason(jsonobject.DecodeFailure)
)

// String returns a short description of the reason, safe to log.
func (r ArgumentsReason) String() string {
	switch r {
	case ArgumentsInvalidJSON:
		return "invalid JSON"
	case ArgumentsSchemaViolation:
		return "schema violation"
	case ArgumentsDecodeFailure:
		return "decode failure"
	default:
		return fmt.Sprintf("ArgumentsReason(%d)", uint8(r))
	}
}

// ArgumentsError describes rejected tool arguments. It matches
// [ErrArguments] with [errors.Is], and Unwrap exposes Err, so errors.Is and
// errors.As also reach the sanitized cause. Neither its message nor Err
// contains raw argument values. Extract it with [errors.As] to a
// *ArgumentsError. Concurrency: not concurrent-safe (plain data; the Runner
// builds one per failure and does not modify it afterwards). The zero value is
// a valid error with empty fields.
type ArgumentsError struct {
	// CallID is the model-assigned call ID.
	CallID string
	// Tool is the called tool's name.
	Tool string
	// Reason classifies the failure.
	Reason ArgumentsReason
	// Err is a sanitized description of the underlying cause.
	Err error
}

// Error implements error. It does not reveal argument values.
func (e *ArgumentsError) Error() string {
	msg := fmt.Sprintf("agents: %s for tool %q (call %q): %s",
		ErrArguments, errfmt.Truncate(e.Tool, errfmt.MaxKindInError), errfmt.Truncate(e.CallID, errfmt.MaxKindInError), e.Reason)
	if e.Err != nil {
		msg += ": " + e.Err.Error()
	}
	return msg
}

// Is reports whether target is ErrArguments.
func (e *ArgumentsError) Is(target error) bool { return target == ErrArguments }

// Unwrap returns the sanitized underlying cause.
func (e *ArgumentsError) Unwrap() error { return e.Err }

// ErrInvalidGuardrail reports an invalid tool guardrail definition from
// [NewInputGuardrail] or [NewOutputGuardrail], such as a bad name or a nil
// function. A bad guardrail list given to a tool does not match it: the error
// of [WithInputGuardrails] and [WithOutputGuardrails] matches [ErrInvalidTool].
var ErrInvalidGuardrail = errors.New("invalid guardrail")

func validateGuardrailName(name string) error {
	return errfmt.ValidateName(ErrInvalidGuardrail, "name", name, MaxNameLen)
}
