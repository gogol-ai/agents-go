package runner

import (
	"bytes"
	"context"
	"fmt"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// guardrailRecord is one evaluation, reported through OnGuardrail.
type guardrailRecord struct {
	name     string
	runLevel bool
	started  time.Time
	duration time.Duration
	verdict  hooks.GuardrailVerdict
	err      error
}

// fireGuardrail reports an evaluated guardrail of the current Agent. call is
// the tool call of a tool guardrail, or nil.
func (s *runState) fireGuardrail(ctx context.Context, kind guardrail.Kind, parallel bool, call *items.FunctionCall, rec guardrailRecord) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.Guardrail, a,
		func(h hooks.Hooks) func(context.Context, hooks.GuardrailInfo) error { return h.OnGuardrail },
		func() hooks.GuardrailInfo {
			info := hooks.GuardrailInfo{ExecutionInfo: s.execInfo(a), Kind: kind, Guardrail: rec.name, RunLevel: rec.runLevel,
				Parallel: parallel, Started: rec.started, Duration: rec.duration, Verdict: rec.verdict, Err: rec.err}
			if call != nil {
				info.CallID, info.ToolName = call.ID, call.Name
			}
			return info
		})
}

// reportGuardrail fires the hook for rec and returns the error the
// evaluation ends with: the guardrail's own error for a tripwire or
// failure (gerr, the hook's error dropped), else the hook's error.
func (s *runState) reportGuardrail(ctx context.Context, kind guardrail.Kind, parallel bool, call *items.FunctionCall, rec guardrailRecord, gerr error) error {
	herr := s.fireGuardrail(ctx, kind, parallel, call, rec)
	if gerr != nil {
		return gerr
	}
	return herr
}

// execInfo describes this execution for an event concerning agent.
func (s *runState) execInfo(ag *agent.Agent) runinfo.ExecutionInfo {
	return runinfo.ExecutionInfo{Agent: ag.Info(), Depth: s.depth, ParentCallID: s.parentCallID, RunID: s.runID, ExecutionID: s.execID,
		ParentExecutionID: s.parentExecID}
}

// dispatchHook invokes the Runner's callbacks, then agent's, each in
// registration order, and stops at the first failure. Each callback gets its
// own info from mk, so no callback can affect another or the Run; mk runs
// only for a registered callback, so an event without callbacks copies
// nothing.
// Cancellation observed after a callback returns takes precedence over its
// error.
func dispatchHook[I any](ctx context.Context, s *runState, name hooks.Name, ag *agent.Agent,
	pick func(hooks.Hooks) func(context.Context, I) error, mk func() I) error {
	call := func(h hooks.Hooks) error {
		fn := pick(h)
		if fn == nil {
			return nil
		}
		info := mk()
		err := callRecoveredErr(func() error { return fn(ctx, info) })
		if ctxErr := ctx.Err(); ctxErr != nil {
			return fmt.Errorf("agents: run cancelled during %s hook: %w", name, ctxErr)
		}
		if err != nil {
			return &hooks.Error{Hook: name, AgentID: ag.ID(), Err: panicCause(err)}
		}
		return nil
	}
	for i := range s.runHooks {
		if err := call(s.runHooks[i]); err != nil {
			return err
		}
	}
	for h := range agentimpl.Hooks(ag) {
		if err := call(h); err != nil {
			return err
		}
	}
	return nil
}

func (s *runState) fireAgentStart(ctx context.Context) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.AgentStart, a,
		func(h hooks.Hooks) func(context.Context, hooks.AgentStartInfo) error { return h.OnAgentStart },
		func() hooks.AgentStartInfo { return hooks.AgentStartInfo{ExecutionInfo: s.execInfo(a)} })
}

// fireAgentEnd reports an accepted final answer. A structured Agent's
// callbacks each receive a freshly decoded value, as output guardrails do, so
// no callback can change the result or another callback's value.
func (s *runState) fireAgentEnd(ctx context.Context, output string) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.AgentEnd, a,
		func(h hooks.Hooks) func(context.Context, hooks.AgentEndInfo) error { return h.OnAgentEnd },
		func() hooks.AgentEndInfo {
			var value any = output
			if ot := a.OutputType(); ot != nil {
				// The text was accepted by the same decoder, so decoding
				// cannot fail; a failure would leave Value as the text.
				if v, err := ot.Decode(output, a.ID()); err == nil {
					value = v
				}
			}
			return hooks.AgentEndInfo{ExecutionInfo: s.execInfo(a), Output: output, Value: value}
		})
}

func (s *runState) fireLLMStart(ctx context.Context, req model.Request) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.LLMStart, a,
		func(h hooks.Hooks) func(context.Context, hooks.LLMStartInfo) error { return h.OnLLMStart },
		func() hooks.LLMStartInfo {
			return hooks.LLMStartInfo{ExecutionInfo: s.execInfo(a), Request: cloneModelRequest(req)}
		})
}

func (s *runState) fireLLMEnd(ctx context.Context, resp model.Response) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.LLMEnd, a,
		func(h hooks.Hooks) func(context.Context, hooks.LLMEndInfo) error { return h.OnLLMEnd },
		func() hooks.LLMEndInfo {
			return hooks.LLMEndInfo{ExecutionInfo: s.execInfo(a), Response: cloneModelResponse(resp)}
		})
}

func (s *runState) fireToolStart(ctx context.Context, call items.FunctionCall, tt tool.Type) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.ToolStart, a,
		func(h hooks.Hooks) func(context.Context, hooks.ToolStartInfo) error { return h.OnToolStart },
		func() hooks.ToolStartInfo {
			return hooks.ToolStartInfo{ExecutionInfo: s.execInfo(a), Call: items.CloneCall(call), ToolType: tt}
		})
}

func (s *runState) fireToolEnd(ctx context.Context, call items.FunctionCall, tt tool.Type, res items.FunctionResult) error {
	a := s.current
	return dispatchHook(ctx, s, hooks.ToolEnd, a,
		func(h hooks.Hooks) func(context.Context, hooks.ToolEndInfo) error { return h.OnToolEnd },
		func() hooks.ToolEndInfo {
			return hooks.ToolEndInfo{ExecutionInfo: s.execInfo(a), Call: items.CloneCall(call), ToolType: tt, Result: items.CloneResult(res)}
		})
}

// fireHandoff reports a handoff from from to the current Agent.
func (s *runState) fireHandoff(ctx context.Context, from *agent.Agent, call items.FunctionCall) error {
	to := s.current
	return dispatchHook(ctx, s, hooks.Handoff, to,
		func(h hooks.Hooks) func(context.Context, hooks.HandoffInfo) error { return h.OnHandoff },
		func() hooks.HandoffInfo {
			return hooks.HandoffInfo{ExecutionInfo: s.execInfo(to), From: from.Info(), To: to.Info(), Call: items.CloneCall(call)}
		})
}

// cloneModelRequest returns a deep, independent copy of req.
func cloneModelRequest(req model.Request) model.Request {
	req.Items = items.Clone(req.Items)
	if req.Tools != nil {
		tools := make([]model.ToolDefinition, len(req.Tools))
		for i, t := range req.Tools {
			t.Parameters = bytes.Clone(t.Parameters)
			t.Native = model.CloneNativeForm(t.Native)
			tools[i] = t
		}
		req.Tools = tools
	}
	req.HostedTools = model.CloneHostedTools(req.HostedTools)
	if req.Output != nil {
		o := *req.Output
		o.Schema = bytes.Clone(o.Schema)
		req.Output = &o
	}
	req.Settings = model.CloneSettings(req.Settings)
	return req
}

// cloneModelResponse returns a deep, independent copy of resp.
func cloneModelResponse(resp model.Response) model.Response {
	if resp.Usage != nil {
		u := *resp.Usage
		resp.Usage = &u
	}
	if resp.Output == nil {
		return resp
	}
	out := make([]model.Output, len(resp.Output))
	for i, o := range resp.Output {
		if o.Text != nil {
			t := *o.Text
			o.Text = &t
		}
		o.Annotations = items.CloneAnnotations(o.Annotations)
		o.Payload = bytes.Clone(o.Payload)
		if o.ToolCall != nil {
			c := items.CloneCall(*o.ToolCall)
			o.ToolCall = &c
		}
		o.Reasoning = items.CloneReasoning(o.Reasoning)
		o.Provider = items.CloneProviderItem(o.Provider)
		out[i] = o
	}
	resp.Output = out
	return resp
}
