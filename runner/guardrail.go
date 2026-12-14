package runner

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
)

// guardrailCheck is one guardrail ready to evaluate.
type guardrailCheck struct {
	name string
	// runLevel marks a guardrail registered on the Runner.
	runLevel bool
	run      func(ctx context.Context) (guardrail.Result, error)
}

// errGuardrailPanicked is the cause a guardrail error records for a
// recovered panic of an input, output, or tool guardrail.
var errGuardrailPanicked = errors.New("guardrail panicked")

// evaluateGuardrails runs checks sequentially in order and stops at the
// first tripwire or failure. It returns the outcomes of the guardrails that
// passed and the terminal error, if any: a *guardrail.TripwireError or a
// *guardrail.Error. Panics are recovered without their value.
//
// after, when not nil, is called with the record of each evaluation on the
// evaluating goroutine, and returns the error the evaluation ends with (see
// runState.reportGuardrail); its error after a passing guardrail stops the
// evaluation.
func evaluateGuardrails(ctx context.Context, kind guardrail.Kind, agentID runinfo.AgentID, checks []guardrailCheck,
	after func(rec guardrailRecord, gerr error) error) ([]guardrail.Outcome, error) {
	var outcomes []guardrail.Outcome
	for _, c := range checks {
		started := time.Now()
		res, err := callGuardrail(func() (guardrail.Result, error) { return c.run(ctx) })
		rec := guardrailRecord{name: c.name, runLevel: c.runLevel, started: started, duration: time.Since(started), verdict: hooks.GuardrailPassed}
		var gerr error
		switch {
		case err != nil:
			gerr = &guardrail.Error{Kind: kind, Guardrail: c.name, AgentID: agentID, Err: err}
			rec.verdict, rec.err = hooks.GuardrailFailed, gerr
		case res.TripwireTriggered:
			gerr = &guardrail.TripwireError{Kind: kind, Guardrail: c.name, AgentID: agentID, Info: res.Info}
			rec.verdict = hooks.GuardrailTripped
		}
		if after != nil {
			gerr = after(rec, gerr)
		}
		if gerr != nil {
			return outcomes, gerr
		}
		outcomes = append(outcomes, guardrail.Outcome{Guardrail: c.name, AgentID: agentID, Result: res})
	}
	return outcomes, nil
}

// callGuardrail runs fn like callRecovered, reporting a panic as
// errGuardrailPanicked.
func callGuardrail[T any](fn func() (T, error)) (T, error) {
	v, err := callRecovered(fn)
	if err == errPanicked {
		err = errGuardrailPanicked
	}
	return v, err
}

// inputChecks prepares agent's input guardrails of the requested mode,
// followed by those of extra (the Runner's, for a root execution).
func inputChecks(ag *agent.Agent, extra []*guardrail.Input, input string, parts []items.ContentPart, parallel bool) []guardrailCheck {
	var checks []guardrailCheck
	gs := ag.InputGuardrails()
	own := len(gs)
	for i, g := range slices.Concat(gs, extra) {
		if g.Parallel() != parallel {
			continue
		}
		in := guardrail.InputData{Agent: ag.Info(), Input: input, Parts: items.CloneParts(parts)}
		checks = append(checks, guardrailCheck{name: g.Name(), runLevel: i >= own, run: func(ctx context.Context) (guardrail.Result, error) {
			return g.Check(ctx, in)
		}})
	}
	return checks
}

// outputChecks prepares agent's output guardrails for a final answer. For a
// structured Agent each guardrail receives its own freshly decoded value, so
// no guardrail can change the result or another guardrail's value.
// extra (the Runner's, for a root execution) follow the Agent's own.
func outputChecks(ag *agent.Agent, extra []*guardrail.Output, text string) []guardrailCheck {
	gs := ag.OutputGuardrails()
	own := len(gs)
	guards := slices.Concat(gs, extra)
	ot := ag.OutputType()
	checks := make([]guardrailCheck, 0, len(guards))
	for i, g := range guards {
		checks = append(checks, guardrailCheck{name: g.Name(), runLevel: i >= own, run: func(ctx context.Context) (guardrail.Result, error) {
			var value any = text
			if ot != nil {
				v, err := ot.Decode(text, ag.ID())
				if err != nil {
					// Unreachable: the text was accepted by the same decoder.
					return guardrail.Result{}, fmt.Errorf("%w: final output no longer decodes", ErrInvalidStep)
				}
				value = v
			}
			if value != nil && !reflect.TypeOf(value).AssignableTo(g.ValueType()) {
				// Unreachable: agent.New and the Run's set-up check
				// assignability.
				return guardrail.Result{}, fmt.Errorf("%w: output guardrail value has unexpected type", ErrInvalidStep)
			}
			return g.Check(ctx, ag.Info(), value, text)
		}})
	}
	return checks
}
