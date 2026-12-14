package runner

import (
	"bytes"
	"context"
	"errors"
	"time"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// toolGuardrailError maps a non-allowing decision or a failure to the Run's
// error. It returns nil for an allow or a reject.
func toolGuardrailError(state *runState, kind guardrail.Kind, name string, call items.FunctionCall, d tool.GuardrailDecision, err error) error {
	if err != nil {
		ge := &guardrail.Error{Kind: kind, Guardrail: name, AgentID: state.current.ID(), Tool: call.Name, CallID: call.ID, Err: err}
		return ge
	}
	if d.Kind() == tool.DecideTripwire {
		return &guardrail.TripwireError{Kind: kind, Guardrail: name, AgentID: state.current.ID(), Tool: call.Name, CallID: call.ID, Info: d.Info()}
	}
	return nil
}

// toolGuardrailRecord describes a tool guardrail evaluation; gerr is its
// tripwire or failure error, if any.
func toolGuardrailRecord(name string, started time.Time, duration time.Duration, d tool.GuardrailDecision, gerr error) guardrailRecord {
	rec := guardrailRecord{name: name, started: started, duration: duration, verdict: hooks.GuardrailPassed}
	var trip *guardrail.TripwireError
	switch {
	case errors.As(gerr, &trip):
		rec.verdict = hooks.GuardrailTripped
	case gerr != nil:
		rec.verdict, rec.err = hooks.GuardrailFailed, gerr
	case d.Kind() == tool.DecideReject:
		rec.verdict = hooks.GuardrailRejected
	}
	return rec
}

func guardInput(state *runState, p preparedCall) tool.InputGuardrailInput {
	return tool.InputGuardrailInput{
		ExecutionInfo: state.execInfo(state.current),
		CallID:        p.call.ID,
		Tool:          p.call.Name,
		ToolType:      p.toolType(),
		Arguments:     bytes.Clone(p.call.Arguments),
	}
}

// checkInputGuardrails evaluates the input guardrails of the executable
// calls, in call order and registration order, on the Run's goroutine,
// before any handler or start hook runs. It returns the calls that still run
// and adds the reasons of the rejected ones to rejected; a tripwire or
// failure fails the batch.
func (e toolExecutor) checkInputGuardrails(ctx context.Context, prepared []preparedCall, state *runState, rejected map[string]string) ([]preparedCall, error) {
	var run []preparedCall
	for _, p := range prepared {
		if p.skipped() {
			run = append(run, p)
			continue
		}
		reject := false
		for _, g := range p.guards.In {
			started := time.Now()
			d, err := callGuardrail(func() (tool.GuardrailDecision, error) { return g.Check(ctx, guardInput(state, p)) })
			duration := time.Since(started)
			if cerr := cancelled(ctx, "during tool guardrail check"); cerr != nil {
				return nil, cerr
			}
			gerr := toolGuardrailError(state, guardrail.KindToolInput, g.Name(), p.call, d, err)
			if gerr := state.reportGuardrail(ctx, guardrail.KindToolInput, false, &p.call,
				toolGuardrailRecord(g.Name(), started, duration, d, gerr), gerr); gerr != nil {
				return nil, gerr
			}
			if d.Kind() == tool.DecideReject {
				rejected[p.call.ID] = d.Message()
				reject = true
				break
			}
		}
		if !reject {
			run = append(run, p)
		}
	}
	return run, nil
}

// checkOutputGuardrails evaluates the output guardrails of a call that
// produced a successful result and returns the result to record.
func (e toolExecutor) checkOutputGuardrails(ctx context.Context, state *runState, p preparedCall, res items.FunctionResult) (items.FunctionResult, error) {
	if res.IsError {
		return res, nil
	}
	call := p.call
	for _, g := range p.guards.Out {
		in := tool.OutputGuardrailInput{InputGuardrailInput: guardInput(state, p), Output: res.Output, Content: items.CloneUserContent(res.Content)}
		started := time.Now()
		d, err := callGuardrail(func() (tool.GuardrailDecision, error) { return g.Check(ctx, in) })
		duration := time.Since(started)
		if cerr := cancelled(ctx, "during tool guardrail check"); cerr != nil {
			return res, cerr
		}
		gerr := toolGuardrailError(state, guardrail.KindToolOutput, g.Name(), call, d, err)
		if gerr := state.reportGuardrail(ctx, guardrail.KindToolOutput, false, &call,
			toolGuardrailRecord(g.Name(), started, duration, d, gerr), gerr); gerr != nil {
			return res, gerr
		}
		if d.Kind() == tool.DecideReject {
			return items.FunctionResult{CallID: call.ID, Output: rejectionOutput(d.Message()), IsError: true}, nil
		}
	}
	return res, nil
}
