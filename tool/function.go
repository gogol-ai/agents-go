// Package tool holds the function tool: the Function type with its options,
// approval policies, tool guardrails, enablement, and timeouts, and the
// provider capability for tool result content. The Runner in package runner
// executes tools; this package only defines and validates them.
//
// # Contracts
//
// Classification. For applications: [FunctionOf], [FunctionFor], the With
// options, [Function] and its read accessors, [Content], [PlainText], the
// approval, enablement and guardrail types and constructors, the error values,
// and the limits. For provider authors: [ResultContentProvider]. Engine
// contract, exported only so that the Runner in package runner can call them
// and not meant for applications: [Function.Prepare], [Invocation], [Outcome],
// [WithDeadline], [Guards] with its methods, [InputGuardrail.Check],
// [OutputGuardrail.Check], [GuardrailDecision] accessors and [DecisionKind],
// [CheckApprovalPolicy], [CheckIsEnabled], [CloneApprovalRequest], and
// [TimeoutOutput].
//
// Ownership: a [Function] copies the schema it is given and every byte slice or
// guardrail it is configured with when it is built, and its accessors return
// independent copies, so nothing the application holds can change a built
// tool and nothing it reads from one can change it either. The values that
// cannot be copied are functions: the handler, [ApprovalPolicy],
// [IsEnabledFunc], and the guardrail functions are shared with the caller and
// must not be changed by it. Options capture their arguments when they are
// created and apply them when the tool is built, so slices passed to an
// option must stay unmodified until the tool is built; an option may be reused
// to build several tools. Values handed to callbacks (arguments, content) are
// independent copies the callback owns.
//
// Concurrency: a [Function] is conditionally safe: it is never modified after
// it is built, so it can be shared freely, and concurrent use is safe exactly
// when its handler and callbacks are. [InputGuardrail], [OutputGuardrail],
// [GuardrailDecision], [DecisionKind] and the other small
// value types are immutable (the guardrails conditionally safe on their
// function). [Guards], [Outcome], [Content], and the input structs are plain
// data and not concurrent-safe. Errors are immutable values.
//
// Zero values: only the zero [GuardrailDecision] (allows), the zero [Guards]
// (none), and the zero input and data structs are usable; a zero [Function],
// [InputGuardrail], or [OutputGuardrail] is not (see the types).
//
// Errors: see [ErrInvalidTool], [ErrInvalidGuardrail], [ErrArguments],
// [ErrExecution], [ErrTimeout], [ErrResult], [ErrLimitExceeded],
// [ErrApprovalCheckFailed]. All of them are matched with [errors.Is], and the
// types [ArgumentsError], [TimeoutError], and [ApprovalCheckError] also with
// [errors.As], including through wrapping.
//
// Lifecycle and cancellation: nothing in this package creates a resource that
// needs releasing. Handlers and callbacks receive the Run's context (a
// handler's also carries the [WithTimeout] deadline) and must honor its
// cancellation; the SDK cannot stop them.
package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"time"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/jsonobject"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

// MaxArgumentsBytes bounds the JSON arguments of one tool call. Arguments
// above it fail with [ErrLimitExceeded].
const MaxArgumentsBytes = 64 << 10

// MaxOutputBytes bounds the serialized result of one tool call. A result above
// it fails with [ErrLimitExceeded].
const MaxOutputBytes = 1 << 20

// MaxNameLen bounds the length of a tool or guardrail name, in bytes.
const MaxNameLen = errfmt.MaxNameLen

// Function is an immutable, application-defined local Go function that a
// model may call. Create one with [FunctionOf]; the zero value is not
// valid. A Function is safe for concurrent use by many Runs when its handler
// and callbacks are (concurrency category: conditionally safe, on the handler
// and on the approval, enablement and guardrail functions it carries; the
// Function itself never changes after construction).
//
// The zero Function, and a nil *Function, are not valid: [Function.Valid]
// reports false and [Function.Prepare] fails with [ErrInvalidTool]; every other
// method panics on a nil receiver and reports zero values on a zero Function.
//
// Handlers run in the caller's process and are not sandboxed. They receive
// the Run context and must honor its cancellation; the SDK cannot stop a
// handler that ignores it.
type Function struct {
	name        string
	description string
	schema      json.RawMessage
	prepare     prepareFunc
	cfg         config
	// returnsContent is set when the handler's output type is Content.
	returnsContent bool
}

// PlainText is a handler output used verbatim as the result's text: it is
// not JSON-encoded (an ordinary string result is), and it is not tool
// content, so it needs no provider capability. A handler returns it by
// having exactly this output type. The text is limited like any output
// ([ErrLimitExceeded]). PlainText is immutable; the empty text is valid.
type PlainText string

// prepareFunc validates and decodes arguments without running the
// handler, returning an invocation to execute later.
type prepareFunc func(args json.RawMessage) (Invocation, error)

// Invocation runs a prepared handler call. The returned error is a
// failure outside the handler (serialization or output limit), which always
// aborts the Run; a handler failure is reported in Outcome instead, so
// that the failure policy can apply to it.
//
// Single-use: an Invocation holds the
// decoded arguments of one call and is meant to run once (see
// [Function.Prepare]). It passes ctx to the handler, which must honor its
// cancellation, and returns what the handler returns: a handler error is
// reported in [Outcome.HandlerErr], not as the second result, and a panic is
// recovered into it. The errors it does return match [ErrResult] (output that
// cannot be serialized or has invalid content) or [ErrLimitExceeded].
// Concurrency category: conditionally safe, on the handler; distinct
// Invocations are independent.
type Invocation func(ctx context.Context) (Outcome, error)

// Outcome is the result of a completed handler call.
//
// Content is an independent copy of the
// parts the handler returned (the handler may reuse its own memory afterwards);
// the receiver of an Outcome owns it. Concurrency: not concurrent-safe (plain
// data). The zero Outcome is a successful call with empty output.
type Outcome struct {
	// Output is the JSON-serialized handler result when handlerErr is nil.
	Output string
	// HandlerErr is the error the handler returned, or a recovered panic.
	HandlerErr error
	// Content is the Content of a Content output, or nil.
	Content *items.UserContent
	// TimedOut reports that the call exceeded its tool's timeout; the
	// handler's output and error are then discarded.
	TimedOut bool
}

// contentOutcome builds the outcome of a handler that returned Content.
// Its text is used as given; invalid content fails the call without quoting
// it.
func contentOutcome(name string, tc Content) (Outcome, error) {
	if err := outputSizeError("tool", name, len(tc.Text)); err != nil {
		return Outcome{}, err
	}
	out := Outcome{Output: tc.Text}
	if len(tc.Parts) > 0 {
		out.Content = &items.UserContent{Parts: items.CloneParts(tc.Parts)}
		if reason := items.ResultContentError(out.Content); reason != "" {
			return Outcome{}, fmt.Errorf("%w: tool %q: result %s", ErrResult, name, reason)
		}
	}
	return out, nil
}

// FunctionOf adapts a typed Go function into a Function.
//
// name must match ^[a-zA-Z0-9_-]{1,64}$. description must not be empty.
// inputSchema is a JSON Schema (Draft 2020-12 unless it declares another
// supported $schema) whose root must be {"type": "object", ...}. Only local
// "#..." references are allowed; remote and file references are rejected and
// never fetched. The schema is copied and compiled once.
//
// In must be a struct, a pointer to a struct, a map with string keys, or an
// interface type, since arguments are always a JSON object.
//
// At call time, arguments are checked against the schema and then decoded
// into In. Arguments in which an object, at any depth, repeats a key are
// rejected as [ArgumentsInvalidJSON] before the schema is consulted: the
// validator would see only the last copy, while encoding/json merges every
// copy into the same struct. Object keys must match struct field JSON names
// exactly (unlike plain encoding/json, which matches case-insensitively), and
// unknown fields are rejected, so the schema must match In. [FunctionFor] generates a
// matching schema from In instead.
//
// Errors: invalid input (a bad name or description, a nil handler, a nil or
// invalid option, an invalid schema, an input type that cannot be decoded from
// an object) fails with an error matching [ErrInvalidTool]; the result is then
// nil. Ownership: inputSchema is copied, so the caller may reuse it; the
// handler and options are kept as given. The returned Function is immutable
// (see [Function]).
//
// The handler's Out value is serialized with [encoding/json]; strings are
// JSON-encoded too. A panic in the handler is recovered and treated as a
// handler error, subject to the Runner's runner.ToolErrorPolicy.
func FunctionOf[In any, Out any](
	name string,
	description string,
	inputSchema json.RawMessage,
	handler func(context.Context, In) (Out, error),
	opts ...Option,
) (*Function, error) {
	if err := validateToolBasics(name, description, handler != nil); err != nil {
		return nil, err
	}
	var cfg config
	if err := errfmt.ApplyOptions(&cfg, opts, ErrInvalidTool, fmt.Sprintf("tool %q: ", name)); err != nil {
		return nil, err
	}
	inType := reflect.TypeFor[In]()
	if !jsonobject.Compatible(inType) {
		return nil, fmt.Errorf("agents: %w: tool %q: input type %s cannot be decoded from a JSON object",
			ErrInvalidTool, name, inType)
	}
	keys := jsonobject.NewKeyPlan(inType)
	schema := bytes.Clone(inputSchema)
	validator, err := compileSchema(name, schema)
	if err != nil {
		return nil, err
	}

	returnsContent := reflect.TypeFor[Out]() == reflect.TypeFor[Content]()
	plain := reflect.TypeFor[Out]() == reflect.TypeFor[PlainText]()
	prepare := func(args json.RawMessage) (Invocation, error) {
		in, err := decodeArguments[In](validator, keys, args)
		if err != nil {
			return nil, err
		}
		return func(ctx context.Context) (Outcome, error) {
			out, herr := callHandler(ctx, handler, in)
			if herr != nil {
				return Outcome{HandlerErr: herr}, nil
			}
			if plain {
				text := string(any(out).(PlainText))
				if err := outputSizeError("tool", name, len(text)); err != nil {
					return Outcome{}, err
				}
				return Outcome{Output: text}, nil
			}
			if returnsContent {
				return contentOutcome(name, any(out).(Content))
			}
			b, err := json.Marshal(out)
			if err != nil {
				return Outcome{}, fmt.Errorf("%w: tool %q: %w", ErrResult, name, err)
			}
			if err := outputSizeError("tool", name, len(b)); err != nil {
				return Outcome{}, err
			}
			return Outcome{Output: string(b)}, nil
		}, nil
	}

	return &Function{name: name, description: description, schema: schema, prepare: prepare, cfg: cfg, returnsContent: returnsContent}, nil
}

// FunctionFor adapts a typed Go function into a Function whose input
// schema is generated from In by [schema.For]. In must be a struct or a
// pointer to one. Apart from where the schema comes from, the tool behaves
// exactly like one built with [FunctionOf]: name, description, and
// handler rules, strict argument validation and decoding, and handler
// execution are the same.
//
//	type WeatherArgs struct {
//		City string `json:"city" jsonschema:"description=City name"`
//		Unit string `json:"unit" jsonschema:"enum=celsius|fahrenheit"`
//	}
//	fn, err := tool.FunctionFor("get_weather", "Get the current weather",
//		func(ctx context.Context, in WeatherArgs) (Weather, error) { ... })
//
// If In has no generated schema, construction fails with an error matching
// both [ErrInvalidTool] and [schema.ErrGeneration]; every other failure matches
// [ErrInvalidTool], and the result is then nil.
func FunctionFor[In any, Out any](
	name string,
	description string,
	handler func(context.Context, In) (Out, error),
	opts ...Option,
) (*Function, error) {
	if err := validateToolBasics(name, description, handler != nil); err != nil {
		return nil, err
	}
	schema, err := schema.OfType(reflect.TypeFor[In]())
	if err != nil {
		return nil, fmt.Errorf("agents: %w: tool %q: %w", ErrInvalidTool, name, err)
	}
	return FunctionOf(name, description, schema, handler, opts...)
}

// validateToolBasics checks the metadata shared by both tool constructors.
func validateToolBasics(name, description string, hasHandler bool) error {
	if err := validateToolName(name); err != nil {
		return err
	}
	if strings.TrimSpace(description) == "" {
		return fmt.Errorf("agents: %w: tool %q: description must not be empty", ErrInvalidTool, name)
	}
	if !hasHandler {
		return fmt.Errorf("agents: %w: tool %q: handler is nil", ErrInvalidTool, name)
	}
	return nil
}

// Name returns the tool's name. Like the other accessors it panics on a nil
// *Function.
func (t *Function) Name() string { return t.name }

// Description returns the tool's description.
func (t *Function) Description() string { return t.description }

func validateToolName(name string) error {
	return errfmt.ValidateName(ErrInvalidTool, "tool name", name, MaxNameLen)
}

func compileSchema(name string, schema []byte) (*jsonschema.Schema, error) {
	return jsonobject.Compile(jsonobject.Subject{
		Label:    "tool",
		Resource: "tools",
		Sentinel: ErrInvalidTool,
	}, name, schema)
}

// decodeArguments runs the argument pipeline: size, JSON syntax and
// object shape, schema validation, then strict typed decoding. Errors are
// ErrLimitExceeded or a *ArgumentsError without CallID/Tool set.
func decodeArguments[In any](validator *jsonschema.Schema, keys *jsonobject.KeyPlan, args json.RawMessage) (In, error) {
	if len(args) > MaxArgumentsBytes {
		var in In
		return in, fmt.Errorf("%w: arguments are %d bytes, limit %d",
			ErrLimitExceeded, len(args), MaxArgumentsBytes)
	}
	in, fail := jsonobject.Decode[In](validator, keys, args, "arguments")
	if fail != nil {
		return in, argsError(ArgumentsReason(fail.Reason), fail.Cause)
	}
	return in, nil
}

func argsError(reason ArgumentsReason, cause error) error {
	return &ArgumentsError{Reason: reason, Err: cause}
}

// outputSizeError reports an output of n bytes over the tool output limit;
// kind is "tool" or "agent tool".
func outputSizeError(kind, name string, n int) error {
	return errfmt.OutputSizeError(ErrLimitExceeded, MaxOutputBytes, kind, name, n)
}

// callHandler runs handler, converting a panic into an error.
func callHandler[In, Out any](ctx context.Context, handler func(context.Context, In) (Out, error), in In) (out Out, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("tool handler panicked: %v", r)
		}
	}()
	return handler(ctx, in)
}

// Schema returns a copy of the tool's JSON Schema for its arguments; the
// caller owns it.
func (t *Function) Schema() json.RawMessage { return bytes.Clone(t.schema) }

// IsEnabled returns the tool's enablement function, or nil. The function is
// the one given to [WithIsEnabled], shared, not copied.
func (t *Function) IsEnabled() IsEnabledFunc { return t.cfg.isEnabled }

// Approval returns the tool's approval policy, or nil. The function is the one
// given to [WithNeedsApproval], shared, not copied.
func (t *Function) Approval() ApprovalPolicy { return t.cfg.approval }

// Guards returns the tool's guardrails. The slices and the guardrails in
// them are independent copies: overwriting them changes nothing in the tool
// (the guardrail functions themselves are shared). A tool without
// guardrails returns the zero [Guards].
func (t *Function) Guards() Guards {
	return Guards{
		In:  cloneGuardrails(t.cfg.guards.In),
		Out: cloneGuardrails(t.cfg.guards.Out),
	}
}

// NativeForm returns an independent copy of the tool's native form hint, or
// nil.
func (t *Function) NativeForm() *model.NativeForm { return model.CloneNativeForm(t.cfg.native) }

// Timeout returns the limit on each call, or zero for none.
func (t *Function) Timeout() time.Duration { return t.cfg.timeout }

// ReturnsContent reports that the handler's output type is [Content].
func (t *Function) ReturnsContent() bool { return t.returnsContent }

// Valid reports that t was built by [FunctionOf] or [FunctionFor]. It is false
// for the zero Function and for nil, and does not panic.
func (t *Function) Valid() bool { return t != nil && t.prepare != nil }

// Prepare validates args against the tool's schema and decodes them without
// running the handler, and returns the invocation that runs it. args
// is only read: the decoded input shares no
// memory with it, so the caller may reuse args at once. Errors match
// [ErrArguments] (an [*ArgumentsError] whose CallID and Tool are empty: the
// Runner fills them in) or [ErrLimitExceeded] for arguments above
// [MaxArgumentsBytes]; nil or empty args are invalid JSON. It applies
// none of the Runner's policies: approval, guardrails, enablement, timeout,
// and failure handling are the Runner's job, not the Invocation's. Each
// Invocation is meant to run once; it holds the decoded arguments, which a
// handler may mutate if In contains a map, slice, or pointer, so prepare a
// new one for every call. Distinct Invocations are independent and may run
// concurrently. Prepare on a zero Function or a nil one returns
// [ErrInvalidTool].
func (t *Function) Prepare(args json.RawMessage) (Invocation, error) {
	if !t.Valid() {
		return nil, fmt.Errorf("agents: %w: tool was not created with FunctionOf or FunctionFor", ErrInvalidTool)
	}
	return t.prepare(args)
}
