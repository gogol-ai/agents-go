package tracing

import (
	"context"
	"errors"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// errToolFailed is the status of a tool span whose call ended in an error
// result, and of the spans its nested execution left open.
var errToolFailed = errors.New("tracing: tool call failed")

// Hooks returns lifecycle hooks that record the Run as spans of the trace in
// the Run's context; a Run without a trace is ignored. Register them with
// [runner.WithRunHooks] (or [agent.WithHooks] to trace one Agent). The
// hooks never fail a Run (every hook returns nil); sensitive data follows the
// trace's [Start] options.
//
// The returned value is immutable, holds no state and no resource, and is
// safe to register on any number of Runners and Agents and to use from many
// concurrent Runs; each Run records into the [Trace] of its own context.
// Hooks record only strings, numbers and booleans, so no memory of the Run
// (tool arguments are copied into strings) is shared with the [Tracer]. They
// do not retain the hook arguments after returning, and do not react to
// context cancellation (they never block).
func Hooks() hooks.Hooks {
	with := func(ctx context.Context, f func(t *Trace)) {
		t := FromContext(ctx)
		if t == nil {
			return
		}
		t.mu.Lock()
		defer t.mu.Unlock()
		if t.ended {
			return
		}
		f(t)
	}
	key := func(e runinfo.ExecutionInfo) execKey { return execKey{e.RunID, e.ExecutionID} }
	callKey := func(e runinfo.ExecutionInfo, id string) toolKey { return toolKey{key(e), id} }
	// parentOf is the entry a new execution's agent span hangs under: the
	// AgentTool call that created it, in the parent execution of the same
	// Run, or nil (the root).
	parentOf := func(t *Trace, e runinfo.ExecutionInfo) *entry {
		if e.ParentCallID != "" {
			return t.tools[toolKey{execKey{e.RunID, e.ParentExecutionID}, e.ParentCallID}]
		}
		return nil
	}
	agentSpan := func(t *Trace, e runinfo.ExecutionInfo) *entry {
		if s := t.agents[key(e)]; s != nil {
			return s
		}
		return parentOf(t, e)
	}
	base := func(e runinfo.ExecutionInfo) []Attribute {
		return []Attribute{Attr(AttrAgentName, e.Agent.Name), Attr(AttrAgentDepth, e.Depth)}
	}

	return hooks.Hooks{
		OnAgentStart: func(ctx context.Context, info hooks.AgentStartInfo) error {
			with(ctx, func(t *Trace) {
				// A span still open under the key (an activation the Run
				// never ended) stays tracked: End ends it.
				t.agents[key(info.ExecutionInfo)] = t.start(ctx, parentOf(t, info.ExecutionInfo),
					SpanInfo{Kind: KindAgent, Name: info.Agent.Name, Attributes: base(info.ExecutionInfo)})
			})
			return nil
		},
		OnAgentEnd: func(ctx context.Context, info hooks.AgentEndInfo) error {
			with(ctx, func(t *Trace) {
				k := key(info.ExecutionInfo)
				if s := t.agents[k]; s != nil {
					var attrs []Attribute
					if t.sensitive {
						attrs = append(attrs, Attr(AttrAgentOutput, info.Output))
					}
					t.finish(s, nil, attrs...)
					delete(t.agents, k)
				}
			})
			return nil
		},
		OnLLMStart: func(ctx context.Context, info hooks.LLMStartInfo) error {
			with(ctx, func(t *Trace) {
				attrs := append(base(info.ExecutionInfo), Attr(AttrLLMModel, info.Request.Model),
					Attr(AttrLLMTools, len(info.Request.Tools)+len(info.Request.HostedTools)))
				if t.sensitive {
					attrs = append(attrs, Attr(AttrLLMInstructions, info.Request.Instructions))
				}
				t.llms[key(info.ExecutionInfo)] = t.start(ctx, agentSpan(t, info.ExecutionInfo),
					SpanInfo{Kind: KindLLM, Name: "llm " + info.Request.Model, Attributes: attrs})
			})
			return nil
		},
		OnLLMEnd: func(ctx context.Context, info hooks.LLMEndInfo) error {
			with(ctx, func(t *Trace) {
				k := key(info.ExecutionInfo)
				if s := t.llms[k]; s != nil {
					var attrs []Attribute
					if u := info.Response.Usage; u != nil {
						attrs = append(attrs, Attr(AttrUsageInputTokens, u.InputTokens),
							Attr(AttrUsageOutputTokens, u.OutputTokens), Attr(AttrUsageTotalTokens, u.TotalTokens))
					}
					t.finish(s, nil, attrs...)
					delete(t.llms, k)
				}
			})
			return nil
		},
		OnToolStart: func(ctx context.Context, info hooks.ToolStartInfo) error {
			with(ctx, func(t *Trace) {
				attrs := append(base(info.ExecutionInfo), Attr(AttrToolName, info.Call.Name),
					Attr(AttrToolCallID, info.Call.ID), Attr(AttrToolType, string(info.ToolType)))
				if t.sensitive {
					attrs = append(attrs, Attr(AttrToolArguments, string(info.Call.Arguments)))
				}
				t.tools[callKey(info.ExecutionInfo, info.Call.ID)] = t.start(ctx, agentSpan(t, info.ExecutionInfo),
					SpanInfo{Kind: KindTool, Name: info.Call.Name, Attributes: attrs})
			})
			return nil
		},
		OnToolEnd: func(ctx context.Context, info hooks.ToolEndInfo) error {
			with(ctx, func(t *Trace) {
				k := callKey(info.ExecutionInfo, info.Call.ID)
				s := t.tools[k]
				if s == nil {
					return
				}
				var err error
				if info.Result.IsError {
					err = errToolFailed
				}
				if info.ToolType == tool.TypeAgent {
					// A nested execution that failed into an error result
					// never ended its own spans; they all descend from
					// this call's span.
					t.closeUnder(s, err)
				}
				attrs := []Attribute{Attr(AttrToolIsError, info.Result.IsError)}
				if t.sensitive {
					attrs = append(attrs, Attr(AttrToolOutput, info.Result.Output))
				}
				t.finish(s, err, attrs...)
				delete(t.tools, k)
			})
			return nil
		},
		OnGuardrail: func(ctx context.Context, info hooks.GuardrailInfo) error {
			with(ctx, func(t *Trace) {
				var parent *entry
				if info.Kind == guardrail.KindToolOutput {
					parent = t.tools[callKey(info.ExecutionInfo, info.CallID)]
				}
				if parent == nil {
					parent = agentSpan(t, info.ExecutionInfo)
				}
				attrs := append(base(info.ExecutionInfo),
					Attr(AttrGuardrailName, info.Guardrail), Attr(AttrGuardrailKind, info.Kind.String()),
					Attr(AttrGuardrailRunLevel, info.RunLevel), Attr(AttrGuardrailParallel, info.Parallel),
					Attr(AttrGuardrailTriggered, info.Verdict == hooks.GuardrailTripped))
				if info.CallID != "" {
					attrs = append(attrs, Attr(AttrToolCallID, info.CallID), Attr(AttrToolName, info.ToolName),
						Attr(AttrGuardrailRejected, info.Verdict == hooks.GuardrailRejected))
				}
				// Recorded after the fact: never tracked as open.
				s := t.tracer.StartSpan(ctx, t.spanOf(parent), SpanInfo{Kind: KindGuardrail, Name: info.Guardrail,
					Attributes: attrs, Start: info.Started})
				endAt(s, info.Err, info.Started.Add(info.Duration))
			})
			return nil
		},
		OnHandoff: func(ctx context.Context, info hooks.HandoffInfo) error {
			with(ctx, func(t *Trace) {
				k := key(info.ExecutionInfo)
				if s := t.agents[k]; s != nil {
					t.finish(s, nil)
					delete(t.agents, k)
				}
				h := t.start(ctx, parentOf(t, info.ExecutionInfo), SpanInfo{Kind: KindHandoff,
					Name:       "handoff " + info.From.Name + " -> " + info.To.Name,
					Attributes: []Attribute{Attr(AttrHandoffFrom, info.From.Name), Attr(AttrHandoffTo, info.To.Name)}})
				t.finish(h, nil)
			})
			return nil
		},
	}
}
