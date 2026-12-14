package agentimpl

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/jsonobject"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/gogol-ai/agents-go/tool"
)

type HandoffCallbackInput struct {
	runinfo.ExecutionInfo
	// To describes the destination Agent.
	To runinfo.AgentInfo
	// Call is a copy of the model's handoff call.
	Call items.FunctionCall
}

type HandoffCallback func(ctx context.Context, in HandoffCallbackInput) error

type HandoffInputData struct {
	runinfo.ExecutionInfo
	// To describes the destination Agent.
	To runinfo.AgentInfo
	// History is a copy of the items the destination's first request would
	// carry, ending with the handoff call and its transfer record.
	History []items.Item
}

type HandoffInputFilter func(ctx context.Context, in HandoffInputData) (HandoffInputData, error)

func WithHandoffCallback(fn HandoffCallback) HandoffOption {
	return func(c *handoffConfig) {
		if fn == nil {
			c.setOptErr(errors.New("handoff callback is nil"))
			return
		}
		c.setCallback(nil, nil, func(ctx context.Context, in HandoffCallbackInput, _ any) error {
			return fn(ctx, in)
		})
	}
}

func WithHandoffInputFor[T any](fn func(ctx context.Context, in HandoffCallbackInput, args T) error) HandoffOption {
	schema, err := schema.OfType(reflect.TypeFor[T]())
	if err != nil {
		return func(c *handoffConfig) { c.setOptErr(err) }
	}
	return WithHandoffInputOf(schema, fn)
}

func WithHandoffInputOf[T any](schema json.RawMessage, fn func(ctx context.Context, in HandoffCallbackInput, args T) error) HandoffOption {
	if fn == nil {
		return func(c *handoffConfig) { c.setOptErr(errors.New("handoff callback is nil")) }
	}
	t := reflect.TypeFor[T]()
	if !jsonobject.Compatible(t) {
		return func(c *handoffConfig) {
			c.setOptErr(fmt.Errorf("handoff input type %s cannot be decoded from a JSON object", t))
		}
	}
	params := json.RawMessage(bytes.Clone(schema))
	validator, err := jsonobject.Compile(jsonobject.Subject{Label: "handoff input", Resource: "handoffs", Sentinel: ErrInvalid}, "input", params)
	if err != nil {
		return func(c *handoffConfig) { c.setOptErr(err) }
	}
	keys := jsonobject.NewKeyPlan(t)
	decode := func(args json.RawMessage) (any, error) {
		if len(args) > tool.MaxArgumentsBytes {
			return nil, fmt.Errorf("arguments are %d bytes, limit %d", len(args), tool.MaxArgumentsBytes)
		}
		v, fail := jsonobject.Decode[T](validator, keys, args, "arguments")
		if fail != nil {
			return nil, fail.Cause
		}
		return v, nil
	}
	return func(c *handoffConfig) {
		c.setCallback(params, decode, func(ctx context.Context, in HandoffCallbackInput, args any) error {
			return fn(ctx, in, args.(T))
		})
	}
}

func WithHandoffInputFilter(fn HandoffInputFilter) HandoffOption {
	return func(c *handoffConfig) {
		switch {
		case fn == nil:
			c.setOptErr(errors.New("handoff input filter is nil"))
		case c.filter != nil:
			c.setOptErr(errors.New("handoff input filter given twice"))
		default:
			c.filter = fn
		}
	}
}

func RemoveAllTools(_ context.Context, in HandoffInputData) (HandoffInputData, error) {
	keep := make([]bool, len(in.History))
	for i := len(in.History) - 1; i >= 0; i-- {
		switch in.History[i].Kind {
		case items.ItemToolCall, items.ItemToolResult, items.ItemProvider:
		case items.ItemReasoning:
			keep[i] = i+1 == len(in.History) || keep[i+1]
		default:
			keep[i] = true
		}
	}
	out := make([]items.Item, 0, len(in.History))
	for i, it := range in.History {
		if keep[i] {
			out = append(out, it)
		}
	}
	in.History = items.Clone(out)
	return in, nil
}

// handoffCallbackFunc is a callback with its decoded arguments, or nil ones
// for a callback without typed input.
type handoffCallbackFunc func(ctx context.Context, in HandoffCallbackInput, args any) error

// setOptErr records the first invalid customization option.
func (c *handoffConfig) setOptErr(err error) {
	if c.optErr == nil {
		c.optErr = err
	}
}

// setCallback installs a callback option, rejecting a second one.
func (c *handoffConfig) setCallback(params json.RawMessage, decode func(json.RawMessage) (any, error), fn handoffCallbackFunc) {
	if c.callback != nil {
		c.setOptErr(errors.New("handoff callback given twice"))
		return
	}
	c.callback, c.parameters, c.decode = fn, params, decode
}

// decodeArgs checks a handoff call's arguments: against the input schema for
// a handoff with typed input, and as an empty object otherwise. It returns
// the decoded value, or nil without typed input.
func (h *handoff) decodeArgs(call *items.FunctionCall) (any, error) {
	if h.target.cfg.decode == nil {
		if !emptyJSONObject(call.Arguments) {
			return nil, fmt.Errorf("agents: %w: handoff %q (call %q) arguments must be an empty JSON object",
				ErrInvalidHandoff, h.name, errfmt.Truncate(call.ID, errfmt.MaxKindInError))
		}
		return nil, nil
	}
	v, err := h.target.cfg.decode(call.Arguments)
	if err != nil {
		return nil, fmt.Errorf("agents: %w: handoff %q (call %q) arguments: %v",
			ErrInvalidHandoff, h.name, errfmt.Truncate(call.ID, errfmt.MaxKindInError), err)
	}
	return v, nil
}

// emptyJSONObject reports whether b is a JSON object with no members,
// ignoring whitespace.
func emptyJSONObject(b []byte) bool {
	t := bytes.TrimSpace(b)
	if len(t) < 2 || t[0] != '{' || t[len(t)-1] != '}' {
		return false
	}
	return len(bytes.TrimSpace(t[1:len(t)-1])) == 0
}
