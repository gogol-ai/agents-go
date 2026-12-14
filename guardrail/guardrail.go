package guardrail

import (
	"context"
	"fmt"
	"reflect"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
)

// Result is the outcome a guardrail function reports. It is extension API,
// passed by value. The zero value passes the check.
type Result struct {
	// TripwireTriggered stops the execution with a [*TripwireError] when
	// true.
	TripwireTriggered bool
	// Info is optional application diagnostics. The SDK passes it through
	// unchanged to [TripwireError.Info] and [Outcome] and never prints it.
	// It is shared by reference, never copied: whatever it points to is read
	// later by the SDK and by the caller of the Run, so the guardrail must
	// not modify it after returning it.
	Info any
}

// Outcome reports one guardrail that passed in a Run's root execution; see
// `agent.Result.Guardrails`. It is application API; Result.Info is
// shared with the guardrail, as documented on [Result].
type Outcome struct {
	// Guardrail is the guardrail's name.
	Guardrail string
	// AgentID identifies the Agent the guardrail is registered on.
	AgentID runinfo.AgentID
	// Result is what the guardrail returned.
	Result Result
}

// Report lists the guardrails that passed in a Run's root execution, each in
// evaluation order. It is application API, produced by the SDK; the slices
// belong to the report's holder.
//
// Tool guardrails that pass are not reported.
type Report struct {
	// Input holds the starting Agent's input guardrails, followed by the
	// Runner's (`runner.WithRunInputGuardrails`).
	Input []Outcome
	// Output holds the output guardrails of the Agent that produced the
	// final answer, followed by the Runner's
	// (`runner.WithRunOutputGuardrails`).
	Output []Outcome
}

// InputData is what an input guardrail checks. It is extension API, owned by
// the guardrail for the duration of the call: Parts is a private copy for
// this guardrail (data included), so modifying it affects neither the model
// request, the history, nor another guardrail.
type InputData struct {
	// Agent describes the Agent that starts the execution.
	Agent runinfo.AgentInfo
	// Input is the execution's new input text: the Run input, or an
	// AgentTool call's "input". Session history is not included.
	Input string
	// Parts are the images and files of the Run's message, in order, or nil.
	// A nested AgentTool execution has none. Each guardrail receives its own
	// copy, so changing it affects neither the model request nor history.
	Parts []items.ContentPart
}

// InputFunc checks the input of an execution. It receives the Run's context
// and must honor its cancellation. A returned error, or a panic, fails the
// Run with an [*Error] (errors.As); a tripwire fails it with a
// [*TripwireError] (errors.As). For a blocking guardrail, cancellation of
// the Run takes precedence over the function's error. The function must be
// safe for concurrent use by concurrent Runs.
type InputFunc func(ctx context.Context, in InputData) (Result, error)

// Input checks the input of every execution its Agent starts: a Run, or a
// nested AgentTool execution. Create one with [NewInput] and register it
// with `agent.WithInputGuardrails`; the zero value is not valid.
//
// An Input is application API. Concurrency: conditionally safe. It is
// immutable and may be shared by any number of Agents and Runners, but it
// calls its function from concurrent Runs concurrently, so the function must
// be safe for that. It is not single-use and holds no resources; the
// function is shared, not copied. The zero value and a nil pointer are
// rejected by `agent.WithInputGuardrails` with `agent.ErrInvalid`
// ([Input.Valid] reports false for them).
type Input struct {
	name     string
	fn       InputFunc
	parallel bool
}

// InputOption customizes an [Input]. Options are applied once by [NewInput]
// and hold no state that applying them changes (immutable); a nil option
// fails construction with [ErrInvalid].
type InputOption func(*inputConfig) error

type inputConfig struct {
	parallel bool
}

// WithParallel makes an input guardrail run concurrently with the
// execution's first model invocation instead of before it.
//
// The SDK then starts one goroutine per such execution, which evaluates its
// parallel guardrails, and joins it before anything from the first model
// response is used: no tool runs, no handoff happens, and nothing is
// recorded or emitted as an item on input that a guardrail later rejects. A
// tripwire cancels the context of that model invocation and discards its
// response; the turn stays counted. Raw stream deltas of that invocation may
// already have been delivered. By default guardrails are blocking.
func WithParallel() InputOption {
	return func(c *inputConfig) error {
		c.parallel = true
		return nil
	}
}

// NewInput defines an input guardrail. name must match ^[a-zA-Z0-9_-]{1,64}$
// and fn must not be nil. The guardrail is blocking unless [WithParallel] is
// given. Every error (invalid name, nil fn, nil or invalid option) matches
// [ErrInvalid] with errors.Is. NewInput does no I/O and takes no context.
func NewInput(name string, fn InputFunc, opts ...InputOption) (*Input, error) {
	if err := validateName(name); err != nil {
		return nil, err
	}
	if fn == nil {
		return nil, fmt.Errorf("agents: %w: guardrail %q: function is nil", ErrInvalid, name)
	}
	var cfg inputConfig
	if err := errfmt.ApplyOptions(&cfg, opts, ErrInvalid, fmt.Sprintf("guardrail %q: ", name)); err != nil {
		return nil, err
	}
	return &Input{name: name, fn: fn, parallel: cfg.parallel}, nil
}

// Name returns the guardrail's name.
func (g *Input) Name() string { return g.name }

// Parallel reports whether the guardrail runs concurrently with the first
// model invocation.
func (g *Input) Parallel() bool { return g.parallel }

// Valid reports whether g was created by [NewInput]: false for a nil
// pointer and the zero value.
func (g *Input) Valid() bool { return g != nil && g.fn != nil }

// Check calls the guardrail's function with in, on the caller's goroutine,
// without recovering a panic. g must be valid ([Input.Valid]); Check does
// not test it and panics on a nil or zero Input.
//
// A Runner prepares in, recovers panics, and turns the result into the
// Run's outcome.
func (g *Input) Check(ctx context.Context, in InputData) (Result, error) {
	return g.fn(ctx, in)
}

// OutputData is what an output guardrail of type T checks. It is extension
// API, owned by the guardrail for the duration of the call: Output is freshly
// decoded for each guardrail and independent of the value placed in the
// result, so modifying what it points to affects neither the result nor
// another guardrail (a text Agent's Output is a string).
type OutputData[T any] struct {
	// Agent describes the Agent that produced the final answer.
	Agent runinfo.AgentInfo
	// Output is the final value: a value decoded from the answer for an
	// Agent with an output type, independent of the one placed in the
	// result, or the final text for a text Agent.
	Output T
	// Text is the exact final text.
	Text string
}

// Output checks the final answer of an execution its Agent completes.
// Create one with [OutputOf] and register it with
// `agent.WithOutputGuardrails`; the zero value is not valid.
//
// An Output is application API. Concurrency: conditionally safe. It is
// immutable and may be shared by any number of Agents and Runners, but it
// calls its function from concurrent Runs concurrently, so the function must
// be safe for that. It is not single-use and holds no resources; the
// function is shared, not copied. The zero value and a nil pointer are
// rejected by `agent.WithOutputGuardrails` with `agent.ErrInvalid`
// ([Output.Valid] reports false for them). A failing function or a tripwire
// is reported as for [InputFunc], and fn must honor the Run's context.
type Output struct {
	name      string
	valueType reflect.Type
	check     func(ctx context.Context, agent runinfo.AgentInfo, value any, text string) (Result, error)
}

// OutputOf defines an output guardrail whose function receives the final
// value as T. name must match ^[a-zA-Z0-9_-]{1,64}$ and fn must not be nil.
//
// `agent.New` checks T against the Agent it is registered on: the
// Agent's output type (`agent.WithOutputType`), or string for a text Agent,
// must be assignable to T ([Output.ValueType]). Use T = any to accept every
// Agent. Every construction error (invalid name, nil fn) matches
// [ErrInvalid] with errors.Is; a T that does not fit the Agent is
// `agent.ErrInvalid` at `agent.New`.
func OutputOf[T any](name string, fn func(ctx context.Context, in OutputData[T]) (Result, error)) (*Output, error) {
	if err := validateName(name); err != nil {
		return nil, err
	}
	if fn == nil {
		return nil, fmt.Errorf("agents: %w: guardrail %q: function is nil", ErrInvalid, name)
	}
	return &Output{
		name:      name,
		valueType: reflect.TypeFor[T](),
		check: func(ctx context.Context, agent runinfo.AgentInfo, value any, text string) (Result, error) {
			v, err := assign[T](value)
			if err != nil {
				return Result{}, fmt.Errorf("agents: output guardrail %q: %w", errfmt.Truncate(name, errfmt.MaxNameLen), err)
			}
			return fn(ctx, OutputData[T]{Agent: agent, Output: v, Text: text})
		},
	}, nil
}

// Name returns the guardrail's name.
func (g *Output) Name() string { return g.name }

// ValueType returns T, the type the guardrail's function receives the final
// value as. The final value of an Agent with output type O, or string for a
// text Agent, must be assignable to it. A reflect.Type is immutable.
func (g *Output) ValueType() reflect.Type { return g.valueType }

// Valid reports whether g was created by [OutputOf]: false for a nil pointer
// and the zero value.
func (g *Output) Valid() bool { return g != nil && g.check != nil }

// Check calls the guardrail's function with the final value, which must be
// assignable to [Output.ValueType] (or nil), and the exact final text, on
// the caller's goroutine, without recovering a panic. The value is assigned
// to T by Go's assignability rules, so a value of an unnamed type reaches a
// guardrail declared for a named type with the same underlying type. A
// value of another type is an error and the function is not called. g must
// be valid ([Output.Valid]); Check does not test it and panics on a nil or
// zero Output.
//
// A Runner decodes a fresh value for each guardrail, recovers panics,
// and turns the result into the Run's outcome.
func (g *Output) Check(ctx context.Context, agent runinfo.AgentInfo, value any, text string) (Result, error) {
	return g.check(ctx, agent, value, text)
}

// assign converts value to T with Go's assignability rules, the rule
// [Output.ValueType] documents: a type assertion alone would reject, for
// example, a map[string]string value for a named map type with that
// underlying type. A nil value gives the zero T.
func assign[T any](value any) (T, error) {
	if v, ok := value.(T); ok || value == nil {
		return v, nil
	}
	var v T
	src, dst := reflect.ValueOf(value), reflect.ValueOf(&v).Elem()
	if !src.Type().AssignableTo(dst.Type()) {
		return v, fmt.Errorf("value of type %s is not assignable to %s", src.Type(), dst.Type())
	}
	dst.Set(src)
	return v, nil
}

func validateName(name string) error {
	return errfmt.ValidateName(ErrInvalid, "name", name, errfmt.MaxNameLen)
}
