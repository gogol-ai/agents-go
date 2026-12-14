package checks

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/tool"
)

// Action is what a tool guardrail built by this package does when its checks
// find something. Any other value is rejected by [ToolInput] and
// [ToolOutput] with an error that matches [guardrail.ErrInvalid]. It
// is immutable; its zero value is not an action.
type Action int

const (
	// Reject stops the call from running ([ToolInput]) or replaces its
	// result ([ToolOutput]) with an error result carrying a fixed message
	// that names the guardrail and the finding kinds; the Run continues.
	Reject Action = iota + 1
	// Tripwire fails the Run with a [*guardrail.TripwireError] whose
	// Info is the *[Report].
	Tripwire
)

// InputOption configures [Input]. A nil InputOption is an error that matches
// [guardrail.ErrInvalid].
type InputOption func(*inputConfig)

type inputConfig struct {
	parallel bool
}

// Parallel runs the input guardrail concurrently with the first model
// invocation of the execution ([guardrail.WithParallel]).
func Parallel() InputOption {
	return func(c *inputConfig) { c.parallel = true }
}

// Input returns an input guardrail named name that scans the execution's
// input text with every check, in order. Any finding trips it, with a
// *[Report] of all findings as the tripwire's Info; a check error fails the
// guardrail. Content parts of the input are not scanned. The returned
// guardrail is immutable and concurrent-safe given concurrent-safe checks,
// and it keeps a copy of the checks slice. At least one check is required;
// a nil check, a nil option, an invalid or duplicate check name, or an
// invalid guardrail name is an error that matches
// [guardrail.ErrInvalid]. Cancellation: the guardrail returns the
// context's error (through the check's own wrapping) when ctx is done.
func Input(name string, checks []Check, opts ...InputOption) (*guardrail.Input, error) {
	if err := validateChecks(checks); err != nil {
		return nil, err
	}
	var c inputConfig
	for _, opt := range opts {
		if opt == nil {
			return nil, invalid("guardrail %q: nil option", name)
		}
		opt(&c)
	}
	checks = append([]Check(nil), checks...)
	fn := func(ctx context.Context, in guardrail.InputData) (guardrail.Result, error) {
		return textResult(ctx, name, checks, in.Input)
	}
	var gopts []guardrail.InputOption
	if c.parallel {
		gopts = append(gopts, guardrail.WithParallel())
	}
	return guardrail.NewInput(name, fn, gopts...)
}

// Output returns an output guardrail named name that scans the exact final
// text with every check. It accepts every Agent, whatever its output type.
// Any finding trips it, with a *[Report] as the tripwire's Info. Ownership,
// concurrency, errors and cancellation are as for [Input].
func Output(name string, checks ...Check) (*guardrail.Output, error) {
	if err := validateChecks(checks); err != nil {
		return nil, err
	}
	checks = append([]Check(nil), checks...)
	return guardrail.OutputOf(name, func(ctx context.Context, in guardrail.OutputData[any]) (guardrail.Result, error) {
		return textResult(ctx, name, checks, in.Text)
	})
}

func textResult(ctx context.Context, name string, checks []Check, text string) (guardrail.Result, error) {
	fs, err := scan(ctx, checks, text, "")
	if err != nil || len(fs) == 0 {
		return guardrail.Result{}, err
	}
	sortFindings(fs)
	return guardrail.Result{TripwireTriggered: true, Info: &Report{Guardrail: name, Findings: fs}}, nil
}

// ToolInput returns a tool input guardrail named name that scans every
// string and number value, at any depth, of the call's decoded JSON
// arguments with every check. Object keys are not scanned. Each finding's Path is the JSON
// Pointer of the value it was made in and its span refers to that value.
// Register it with [tool.WithInputGuardrails] or
// `agent.WithAgentToolInputGuardrails`. The arguments are only read. A
// check error, or arguments that are not valid JSON, fails the guardrail.
// Ownership, concurrency, errors and cancellation are as for [Input]; an
// invalid action is rejected the same way.
func ToolInput(name string, action Action, checks ...Check) (*tool.InputGuardrail, error) {
	if err := validateTool(action, checks); err != nil {
		return nil, err
	}
	checks = append([]Check(nil), checks...)
	return tool.NewInputGuardrail(name, func(ctx context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		values, err := stringValues(in.Arguments)
		if err != nil {
			return tool.GuardrailDecision{}, fmt.Errorf("guardrails: decoding arguments: %w", err)
		}
		fs, err := scanValues(ctx, checks, values)
		if err != nil {
			return tool.GuardrailDecision{}, err
		}
		return toolDecision(name, action, "call", fs), nil
	})
}

// ToolOutput returns a tool output guardrail named name that scans the
// result text of a successful call with every check. A result that is valid
// JSON, such as the encoded value of a typed handler, is scanned value by
// value like the arguments of [ToolInput], so escapes cannot hide a match;
// any other text, such as [tool.PlainText], is scanned as is. Content parts
// of the result are not scanned. Register it with [tool.WithOutputGuardrails]
// or `agent.WithAgentToolOutputGuardrails`. Ownership, concurrency, errors
// and cancellation are as for [ToolInput].
func ToolOutput(name string, action Action, checks ...Check) (*tool.OutputGuardrail, error) {
	if err := validateTool(action, checks); err != nil {
		return nil, err
	}
	checks = append([]Check(nil), checks...)
	return tool.NewOutputGuardrail(name, func(ctx context.Context, in tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		values := []stringValue{{text: in.Output}}
		if json.Valid([]byte(in.Output)) {
			var err error
			if values, err = stringValues(json.RawMessage(in.Output)); err != nil {
				return tool.GuardrailDecision{}, fmt.Errorf("guardrails: decoding result: %w", err)
			}
		}
		fs, err := scanValues(ctx, checks, values)
		if err != nil {
			return tool.GuardrailDecision{}, err
		}
		return toolDecision(name, action, "result", fs), nil
	})
}

func scanValues(ctx context.Context, checks []Check, values []stringValue) ([]Finding, error) {
	var all []Finding
	for _, v := range values {
		fs, err := scan(ctx, checks, v.text, v.path)
		if err != nil {
			return nil, err
		}
		all = append(all, fs...)
	}
	return all, nil
}

func validateTool(action Action, checks []Check) error {
	if action != Reject && action != Tripwire {
		return invalid("unknown action %d", int(action))
	}
	return validateChecks(checks)
}

func toolDecision(name string, action Action, what string, fs []Finding) tool.GuardrailDecision {
	if len(fs) == 0 {
		return tool.Allow()
	}
	sortFindings(fs)
	r := &Report{Guardrail: name, Findings: fs}
	if action == Tripwire {
		return tool.Tripwire(r)
	}
	return tool.RejectContent(fmt.Sprintf("guardrail %q rejected the %s: %s", name, what, strings.Join(r.Kinds(), ", ")))
}

type stringValue struct {
	path string
	text string
}

// stringValues decodes JSON and returns its string and number values with their JSON
// Pointers, objects in key order and arrays in index order.
func stringValues(raw json.RawMessage) ([]stringValue, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	var out []stringValue
	var walk func(path string, v any)
	walk = func(path string, v any) {
		switch x := v.(type) {
		case string:
			out = append(out, stringValue{path, x})
		case json.Number:
			out = append(out, stringValue{path, string(x)})
		case []any:
			for i, e := range x {
				walk(path+"/"+strconv.Itoa(i), e)
			}
		case map[string]any:
			keys := make([]string, 0, len(x))
			for k := range x {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				walk(path+"/"+pointerEscape(k), x[k])
			}
		}
	}
	walk("", v)
	return out, nil
}

func pointerEscape(s string) string {
	return strings.NewReplacer("~", "~0", "/", "~1").Replace(s)
}
