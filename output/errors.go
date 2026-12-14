package output

import (
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/jsonobject"
	"github.com/gogol-ai/agents-go/internal/outputtext"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
)

// Structured output errors.
var (
	// ErrInvalidType reports an invalid [Type] definition: an invalid or
	// non-object schema, a Go type that cannot be decoded from a JSON
	// object, an invalid schema name, or a nil option.
	ErrInvalidType = errors.New("invalid output type")

	// ErrInvalidFinal reports a final answer that does not satisfy the
	// output type of the Agent that produced it. It wraps
	// [model.ErrInvalidResponse]; the concrete error is an [*Error]. The SDK
	// never repairs such an answer. It retries one only when
	// `runner.WithInvalidFinalOutputRetries` asks it to, by telling the
	// model what was wrong; a handler registered with
	// `runner.WithRecoveryHandler` can replace the root
	// execution's answer.
	ErrInvalidFinal = fmt.Errorf("invalid final output: %w", model.ErrInvalidResponse)
)

// Reason classifies an [Error]. It is an immutable value, usable in its zero
// state (which matches no listed reason).
type Reason uint8

const (
	// ReasonInvalidJSON means the final text is not a single JSON object
	// (including empty text), or an object in it repeats a key (compared
	// after unescaping).
	ReasonInvalidJSON Reason = Reason(jsonobject.InvalidJSON)
	// ReasonSchemaViolation means the JSON object violates the output schema.
	ReasonSchemaViolation Reason = Reason(jsonobject.SchemaViolation)
	// ReasonDecodeFailure means the schema-valid object could not be decoded
	// into the output Go type with exact field names and no unknown fields.
	ReasonDecodeFailure Reason = Reason(jsonobject.DecodeFailure)
)

func (r Reason) String() string {
	switch r {
	case ReasonInvalidJSON:
		return "invalid JSON"
	case ReasonSchemaViolation:
		return "schema violation"
	case ReasonDecodeFailure:
		return "decode failure"
	default:
		return fmt.Sprintf("FinalOutputReason(%d)", uint8(r))
	}
}

// Error describes a rejected structured final answer. It matches
// [ErrInvalidFinal], [model.ErrInvalidResponse], and its cause with
// [errors.Is]. Neither its message nor Err contains model output text or
// decoded values.
//
// The rejected text is kept privately and handed only to an
// invalid-final-output handler; it appears in none of Error, Err, Unwrap,
// or any fmt verb, %#v included, whether an *Error or a copied Error value
// is formatted. Reflection can still read it; it is not a security
// boundary.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type Error struct {
	// AgentID identifies the Agent whose output type rejected the answer.
	AgentID runinfo.AgentID
	// Reason classifies the failure.
	Reason Reason
	// Err is a sanitized description of the underlying cause.
	Err error

	// output points to the rejected text. The Runner reads it through
	// internal/outputtext to give it to an invalid-final-output handler;
	// it is never part of the message or the Unwrap chain. It is a pointer
	// so that fmt, which does not follow pointers inside a struct, prints
	// an address rather than the text when an Error value (not only a
	// pointer) is formatted with any verb. The string is never changed, so
	// copies of an Error may share it.
	output *string
}

func init() {
	outputtext.Register(rejectedText)
}

// rejectedText is the module-internal read of an Error's rejected text.
func rejectedText(err error) string {
	if e, ok := err.(*Error); ok && e != nil && e.output != nil {
		return *e.output
	}
	return ""
}

// GoString implements fmt.GoStringer for the %#v verb of an *Error: it
// shows the exported fields only, instead of fmt's default form with the
// address of the private rejected text.
func (e *Error) GoString() string {
	if e == nil {
		return "(*output.Error)(nil)"
	}
	return fmt.Sprintf("&output.Error{AgentID:%q, Reason:%d, Err:%#v}", e.AgentID, e.Reason, e.Err)
}

// Error implements error.
func (e *Error) Error() string {
	msg := fmt.Sprintf("agents: %s: agent %q: %s",
		ErrInvalidFinal, errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError), e.Reason)
	return msg + errfmt.CauseSuffix(e.Err, "")
}

// Unwrap returns [ErrInvalidFinal] and the sanitized cause.
func (e *Error) Unwrap() []error {
	return errfmt.WithCause(ErrInvalidFinal, e.Err)
}
