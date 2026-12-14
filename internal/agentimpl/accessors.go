package agentimpl

import (
	"context"
	"encoding/json"
	"iter"
	"slices"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/clone"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// This file holds the read-only accessors of an Agent's configuration
// beyond its identity, model, and instructions (agent.go), and those of
// the registered AgentTools, handoffs, and tool-use behavior. Nothing they
// return changes the Agent: strings, numbers, and flags are values;
// collections are new slices; function tools, AgentTools, and guardrails
// are copies of the registered objects; model settings are a deep copy;
// handoffs are read-only [HandoffView]s; functions (callbacks) and Agents
// are shared under their own contracts. They are safe for concurrent use.

// Validate reports whether a is usable: an error matching [ErrInvalid] for
// a nil Agent or one not created with [New]. It may be called on a nil
// Agent; the other accessors panic on one.
func (a *Agent) Validate() error { return a.validate() }

// InstructionsFunc returns the Agent's instructions function
// ([WithInstructionsFunc]), shared, or nil for an Agent with static
// instructions.
func (a *Agent) InstructionsFunc() InstructionsFunc { return a.instructionsFunc }

// Settings returns a deep copy of the Agent's own model settings
// ([WithModelSettings]).
func (a *Agent) Settings() model.Settings { return model.CloneSettings(a.settings) }

// Tools returns copies of the Agent's function tools, in registration order,
// or nil when it has none.
func (a *Agent) Tools() []*tool.Function { return clone.All(a.tools) }

// Tool returns a copy of the Agent's function tool named name and true, or
// nil and false when the Agent has none by that name.
func (a *Agent) Tool(name string) (*tool.Function, bool) {
	return cloneOne(a.toolIndex[name])
}

// AgentTools returns copies of the Agent's AgentTools, in registration
// order, or nil when it has none.
func (a *Agent) AgentTools() []*AgentTool { return clone.All(a.agentTools) }

// AgentTool returns a copy of the Agent's AgentTool named name and true, or
// nil and false when the Agent has none by that name.
func (a *Agent) AgentTool(name string) (*AgentTool, bool) {
	return cloneOne(a.agentToolIndex[name])
}

// Handoffs returns views of the Agent's handoffs, in registration order, or
// nil when it has none.
func (a *Agent) Handoffs() []HandoffView {
	if a.handoffs == nil {
		return nil
	}
	out := make([]HandoffView, len(a.handoffs))
	for i, h := range a.handoffs {
		out[i] = HandoffView{h: h}
	}
	return out
}

// Handoff returns a view of the Agent's handoff whose operation is named
// name and true, or the zero view and false when the Agent has none by that
// name.
func (a *Agent) Handoff(name string) (HandoffView, bool) {
	h, ok := a.handoffIndex[name]
	if !ok {
		return HandoffView{}, false
	}
	return HandoffView{h: h}, true
}

// Hooks yields the Agent's hook sets in registration order. Each hook set
// is a value copy; its callbacks are shared.
func Hooks(a *Agent) iter.Seq[hooks.Hooks] {
	return func(yield func(hooks.Hooks) bool) {
		for _, h := range a.hooks {
			if !yield(h) {
				return
			}
		}
	}
}

// ToolUse returns the Agent's tool-use behavior ([WithToolUseBehavior]), an
// immutable value.
func ToolUse(a *Agent) ToolUseBehavior { return a.toolUse }

// AcceptsOutputGuardrail reports whether g, an output guardrail registered
// elsewhere (on a runner.Runner), can receive the Agent's final value: the
// value type of g must be assignable from the Agent's output type, or from
// string for text. g must be valid ([guardrail.Output.Valid]);
// AcceptsOutputGuardrail does not test it and panics on a nil or zero
// Output.
func (a *Agent) AcceptsOutputGuardrail(g *guardrail.Output) bool {
	return guardrailAccepts(g, a.outputType)
}

// HasEnablement reports whether any of the Agent's operations (function
// tools, AgentTools, handoffs) has an is-enabled function, so that each
// request must evaluate them.
func HasEnablement(a *Agent) bool { return a.hasEnablement }

// cloneOne returns a copy of *g and true, or nil and false for a nil g.
func cloneOne[G any](g *G) (*G, bool) {
	if g == nil {
		return nil, false
	}
	c := *g
	return &c, true
}

type HandoffView struct {
	h *handoff
}

// Name returns the handoff's model-visible operation name.
func (v HandoffView) Name() string { return v.h.name }

// Description returns the handoff's model-visible description.
func (v HandoffView) Description() string { return v.h.description }

// Target returns the destination Agent, shared, or nil when its Ref is
// not bound yet.
func (v HandoffView) Target() *Agent { return v.h.target.resolve() }

// TargetName returns the destination's name as known when the handoff was
// declared: the Agent's name, or the Ref's.
func (v HandoffView) TargetName() string { return v.h.target.targetName() }

// Parameters returns a copy of the handoff's model-visible argument schema:
// the schema of its typed input ([WithHandoffInputFor],
// [WithHandoffInputOf]), or an empty object's for a handoff without typed
// input.
func (v HandoffView) Parameters() json.RawMessage {
	if p := v.h.target.cfg.parameters; p != nil {
		return slices.Clone(p)
	}
	return json.RawMessage(handoffParameters)
}

// HasTypedInput reports whether the handoff takes typed input, whose
// arguments DecodeArgs decodes into a value.
func (v HandoffView) HasTypedInput() bool { return v.h.target.cfg.decode != nil }

// DecodeArgs checks the arguments of call, a call of this handoff: against
// the input schema for a handoff with typed input, returning the decoded
// value, and as an empty JSON object otherwise, returning nil. A failure
// matches [ErrInvalidHandoff]. It only reads call.
func (v HandoffView) DecodeArgs(call *items.FunctionCall) (any, error) { return v.h.decodeArgs(call) }

// Callback returns the handoff's callback, shared, or nil when it has none.
// It receives the arguments DecodeArgs returned.
func (v HandoffView) Callback() func(ctx context.Context, in HandoffCallbackInput, args any) error {
	return v.h.target.cfg.callback
}

// Filter returns the handoff's input filter ([WithHandoffInputFilter]),
// shared, or nil when it has none.
func (v HandoffView) Filter() HandoffInputFilter { return v.h.target.cfg.filter }

// IsEnabled returns the handoff's is-enabled function
// ([WithHandoffIsEnabled]), shared, or nil when it is always enabled.
func (v HandoffView) IsEnabled() tool.IsEnabledFunc { return v.h.target.cfg.isEnabled }

// Target returns the AgentTool's target Agent, shared, or nil when its
// Ref is not bound yet.
func (t *AgentTool) Target() *Agent { return t.resolve() }

// TargetName returns the target's name as known when the AgentTool was
// constructed: the Agent's name, or the Ref's.
func (t *AgentTool) TargetName() string { return t.targetName() }

// Parameters returns a copy of the fixed model-visible argument schema of
// every AgentTool: an object with a required string "input".
func (t *AgentTool) Parameters() json.RawMessage { return json.RawMessage(agentToolParameters) }

// AgentToolMaxTurns returns the local model-turn limit of each invocation set with
// [WithAgentToolMaxTurns], or 0 when none was set and runner.DefaultMaxTurns
// applies; it is not the effective limit.
func AgentToolMaxTurns(t *AgentTool) int { return t.maxTurns }

// AgentToolApproval returns the AgentTool's approval policy
// ([WithAgentToolNeedsApproval]), shared, or nil when its calls need no
// approval.
func AgentToolApproval(t *AgentTool) tool.ApprovalPolicy { return t.approval }

// AgentToolGuards returns the AgentTool's tool guardrails
// ([WithAgentToolInputGuardrails], [WithAgentToolOutputGuardrails]): new
// slices of copies of the guardrails.
func AgentToolGuards(t *AgentTool) tool.Guards {
	return tool.Guards{In: clone.All(t.guards.In), Out: clone.All(t.guards.Out)}
}

// AgentToolIsEnabled returns the AgentTool's is-enabled function
// ([WithAgentToolIsEnabled]), shared, or nil when it is always enabled.
func AgentToolIsEnabled(t *AgentTool) tool.IsEnabledFunc { return t.isEnabled }

// AgentToolExtractor returns the AgentTool's output extractor
// ([WithAgentToolOutputExtractor]), shared, or nil for the default
// conversion.
func AgentToolExtractor(t *AgentTool) AgentToolOutputExtractor { return t.extractor }

// PickToolResult returns the result that ends the execution under a built-in behavior
// ([StopOnFirstTool], [StopAtTools]): the first result, in call order, that
// is not an error and, for StopAtTools, names one of its tools, and true. It
// returns false when none qualifies and for [RunLLMAgain] and
// [ToolsToFinalOutput], which pick nothing. It only reads results, and the
// result it returns is the element of results as is, not a copy: its
// mutable values (Call.Arguments, Result.Content) stay shared
// with the caller's slice.
func PickToolResult(b ToolUseBehavior, results []ToolCallResult) (ToolCallResult, bool) {
	if b.mode != toolUseStopOnFirst && b.mode != toolUseStopAt {
		return ToolCallResult{}, false
	}
	return b.pick(results)
}

// ToolUseFunc returns the function of a [ToolsToFinalOutput] behavior, shared, or
// nil for the built-in behaviors.
func ToolUseFunc(b ToolUseBehavior) func(context.Context, ToolResultsInput) (ToolUseDecision, error) {
	return b.fn
}
