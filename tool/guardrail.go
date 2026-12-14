package tool

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
)

// DecisionKind says what a [GuardrailDecision] decides. It is immutable. For
// the Runner, which switches over it; applications build decisions with
// [Allow], [RejectContent], and [Tripwire] and do not read the kind.
type DecisionKind uint8

// Decision kinds.
const (
	// DecideAllow lets the call or result through. It is the zero value.
	DecideAllow DecisionKind = iota
	// DecideReject replaces the call or result with an error result.
	DecideReject
	// DecideTripwire fails the Run.
	DecideTripwire
)

// GuardrailDecision is what a tool guardrail decides about a call. Build
// one with [Allow], [RejectContent], or [Tripwire]; the zero
// value allows.
//
// A decision is an immutable value, safe to copy and share, with one
// exception: the info of a tripwire is held, not copied, so a pointer, map, or
// slice passed to [Tripwire] stays shared with the application, which must
// then not modify it while the Run can still return it.
type GuardrailDecision struct {
	kind    DecisionKind
	message string
	info    any
}

// Allow lets the call, or its result, through.
func Allow() GuardrailDecision { return GuardrailDecision{} }

// RejectContent stops the call from running (input guardrail) or
// replaces its result (output guardrail) with an error result carrying
// message. message is model-visible: do not put secrets in it. An empty
// message becomes a fixed generic one. The string is immutable, so the
// decision shares nothing mutable.
func RejectContent(message string) GuardrailDecision {
	return GuardrailDecision{kind: DecideReject, message: message}
}

// Tripwire fails the Run with a *guardrail.TripwireError. info is
// passed through unchanged to the error and never printed: it is not copied,
// so the application keeps ownership and, when info holds mutable memory,
// must not modify it afterwards. A nil info is valid.
func Tripwire(info any) GuardrailDecision {
	return GuardrailDecision{kind: DecideTripwire, info: info}
}

// InputGuardrailInput is what a tool input guardrail checks. The guardrail
// owns the input: Arguments is an independent copy it may modify. Concurrency:
// not concurrent-safe (plain data).
type InputGuardrailInput struct {
	// ExecutionInfo identifies the Agent and execution of the call.
	runinfo.ExecutionInfo
	// CallID, Tool, and ToolType identify the call.
	CallID   string
	Tool     string
	ToolType Type
	// Arguments is an independent copy of the call's validated JSON
	// arguments.
	Arguments json.RawMessage
}

// OutputGuardrailInput is what a tool output guardrail checks. The guardrail
// owns the input: Arguments and Content are independent copies it may modify.
// Concurrency: not concurrent-safe (plain data).
type OutputGuardrailInput struct {
	InputGuardrailInput
	// Output is the call's successful result text.
	Output string
	// Content is an independent copy of the images and files the call
	// returned ([Content]), or nil.
	Content *items.UserContent
}

// InputGuardrailFunc checks a tool call before it runs. It receives the
// Run's context and must honor its cancellation. A returned error, or a
// panic, fails the Run with a *guardrail.Error. A nil function is not valid:
// [NewInputGuardrail] rejects it with [ErrInvalidGuardrail]. Concurrency
// category: conditionally safe: concurrent Runs that share the tool call it
// concurrently, so it must be safe for that. It may keep the decision's
// info only as [Tripwire] describes.
//
// Error messages of tool guardrails never include arguments, results, info, or
// panic values.
type InputGuardrailFunc func(ctx context.Context, in InputGuardrailInput) (GuardrailDecision, error)

// OutputGuardrailFunc checks the successful result of a tool call. It has the
// contract of [InputGuardrailFunc], with [NewOutputGuardrail] rejecting a nil
// function.
type OutputGuardrailFunc func(ctx context.Context, in OutputGuardrailInput) (GuardrailDecision, error)

// InputGuardrail checks the arguments of calls to the tools it is
// registered on, before the handler runs. Create one with
// [NewInputGuardrail]. It is immutable (concurrency category: conditionally
// safe, on its function, which must be safe for concurrent use by concurrent
// Runs). The zero InputGuardrail and a nil *InputGuardrail are not valid: tool
// registration rejects them, [InputGuardrail.Name] panics on nil, and
// [InputGuardrail.Check] panics on a guardrail without a function. Registering
// a guardrail on a tool copies the struct, so later changes through the
// caller's pointer cannot reach the tool; the function is shared.
type InputGuardrail struct {
	name string
	fn   InputGuardrailFunc
}

// OutputGuardrail checks the successful results of calls to the tools it
// is registered on, before the model sees them. Create one with
// [NewOutputGuardrail]. It has the contract of [InputGuardrail]: immutable,
// conditionally safe on its function, and not valid as a zero value or nil.
type OutputGuardrail struct {
	name string
	fn   OutputGuardrailFunc
}

// NewInputGuardrail defines a tool input guardrail. name must match
// ^[a-zA-Z0-9_-]{1,64}$ and fn must not be nil; otherwise the result is nil and
// the error matches [ErrInvalidGuardrail]. fn is kept, not copied.
func NewInputGuardrail(name string, fn InputGuardrailFunc) (*InputGuardrail, error) {
	if err := validateGuardrailName(name); err != nil {
		return nil, err
	}
	if fn == nil {
		return nil, fmt.Errorf("agents: %w: guardrail %q: function is nil", ErrInvalidGuardrail, name)
	}
	return &InputGuardrail{name: name, fn: fn}, nil
}

// NewOutputGuardrail defines a tool output guardrail, with the rules of
// [NewInputGuardrail].
func NewOutputGuardrail(name string, fn OutputGuardrailFunc) (*OutputGuardrail, error) {
	if err := validateGuardrailName(name); err != nil {
		return nil, err
	}
	if fn == nil {
		return nil, fmt.Errorf("agents: %w: guardrail %q: function is nil", ErrInvalidGuardrail, name)
	}
	return &OutputGuardrail{name: name, fn: fn}, nil
}

// Name returns the guardrail's name. It panics on a nil receiver.
func (g *InputGuardrail) Name() string { return g.name }

// Name returns the guardrail's name.
func (g *OutputGuardrail) Name() string { return g.name }

// Guards are the tool guardrails registered on one tool. Applications
// register guardrails with [WithInputGuardrails] and [WithOutputGuardrails].
//
// The zero Guards has none. Concurrency: not concurrent-safe (plain data).
// [Function.Guards] returns an independent copy; the guardrail functions in it
// are shared.
type Guards struct {
	In  []*InputGuardrail
	Out []*OutputGuardrail
}

// SetIn registers the tool input guardrails gs, once. The guardrails are
// copied (the function values are shared) and
// gs is not kept, so the caller may reuse it. A nil or empty gs registers an
// empty list and still counts as given. It fails with a plain error (not
// matching [ErrInvalidGuardrail]) for a second call, a nil or unconstructed
// guardrail, or a repeated name, and then changes nothing. [WithInputGuardrails]
// turns the failure into [ErrInvalidTool].
func (t *Guards) SetIn(gs []*InputGuardrail) error {
	if t.In != nil {
		return errors.New("tool input guardrails given twice")
	}
	err := checkGuardList(gs, "input", "NewInputGuardrail", func(g *InputGuardrail) (string, bool) {
		return g.name, g.fn != nil
	})
	if err != nil {
		return err
	}
	t.In = cloneGuardrails(gs)
	if t.In == nil {
		t.In = []*InputGuardrail{}
	}
	return nil
}

// SetOut registers the tool output guardrails gs, once, with the contract of
// [Guards.SetIn].
func (t *Guards) SetOut(gs []*OutputGuardrail) error {
	if t.Out != nil {
		return errors.New("tool output guardrails given twice")
	}
	err := checkGuardList(gs, "output", "NewOutputGuardrail", func(g *OutputGuardrail) (string, bool) {
		return g.name, g.fn != nil
	})
	if err != nil {
		return err
	}
	t.Out = cloneGuardrails(gs)
	if t.Out == nil {
		t.Out = []*OutputGuardrail{}
	}
	return nil
}

// cloneGuardrails returns copies of the guardrails in src, so that neither
// the caller's objects nor the registered ones can be overwritten through
// the other. It returns nil for a nil src and an empty slice otherwise.
func cloneGuardrails[T any](src []*T) []*T {
	if src == nil {
		return nil
	}
	dst := make([]*T, len(src))
	for i, g := range src {
		if g != nil {
			c := *g
			dst[i] = &c
		}
	}
	return dst
}

// checkGuardList rejects a nil or unconstructed guardrail and a name
// registered twice; describe returns a guardrail's name and whether it was
// constructed.
func checkGuardList[G any](gs []*G, kind, ctor string, describe func(*G) (string, bool)) error {
	seen := map[string]struct{}{}
	for _, g := range gs {
		if g == nil {
			return fmt.Errorf("tool %s guardrail is nil or not created with %s", kind, ctor)
		}
		name, ok := describe(g)
		if !ok {
			return fmt.Errorf("tool %s guardrail is nil or not created with %s", kind, ctor)
		}
		if _, dup := seen[name]; dup {
			return fmt.Errorf("tool %s guardrail %q is registered twice", kind, name)
		}
		seen[name] = struct{}{}
	}
	return nil
}

// WithInputGuardrails registers tool input guardrails on a function
// tool, evaluated in the order given. Invalid or duplicate guardrails, or
// the option given twice, fail construction with [ErrInvalidTool]. The slice
// and the guardrails are copied when the option is created, so the caller may
// modify them afterwards.
func WithInputGuardrails(guards ...*InputGuardrail) Option {
	guards = cloneGuardrails(guards)
	return func(c *config) error { return errfmt.InvalidOption(ErrInvalidTool, c.guards.SetIn(guards)) }
}

// WithOutputGuardrails registers tool output guardrails on a function
// tool, with the rules of [WithInputGuardrails].
func WithOutputGuardrails(guards ...*OutputGuardrail) Option {
	guards = cloneGuardrails(guards)
	return func(c *config) error { return errfmt.InvalidOption(ErrInvalidTool, c.guards.SetOut(guards)) }
}

// Kind reports what d decides.
func (d GuardrailDecision) Kind() DecisionKind { return d.kind }

// Message is the model-visible message of a rejection, possibly empty.
func (d GuardrailDecision) Message() string { return d.message }

// Info is the value a tripwire decision carries: the one given to [Tripwire],
// shared, not copied.
func (d GuardrailDecision) Info() any { return d.info }

// Check runs the guardrail's function with ctx and in, and returns its result
// unchanged. It adds no recovery and no
// cancellation of its own: the function must honor ctx. It panics on a nil
// receiver or a guardrail not made by [NewInputGuardrail].
func (g *InputGuardrail) Check(ctx context.Context, in InputGuardrailInput) (GuardrailDecision, error) {
	return g.fn(ctx, in)
}

// Check runs the guardrail's function with ctx and in, and returns its result
// unchanged. It has the contract of
// [InputGuardrail.Check].
func (g *OutputGuardrail) Check(ctx context.Context, in OutputGuardrailInput) (GuardrailDecision, error) {
	return g.fn(ctx, in)
}
