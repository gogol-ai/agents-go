package agent

import (
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// Agent is an immutable, declarative agent configuration. It is application
// API.
//
// An Agent holds no execution state and does not reference a Runner. Its
// configuration, including tools registered with [WithTools], AgentTools
// registered with [WithAgentTools], hosted tools registered with
// [WithHostedTools], and handoffs registered with [WithHandoffs], cannot
// change after construction.
//
// Concurrency: conditionally safe. The Agent itself is immutable and may be
// shared by any number of Runners and goroutines, but concurrent Runs call
// the callbacks it carries (tool handlers, the instructions function, hooks,
// guardrails, tool use behavior, handoff callbacks and filters, enablement
// functions) concurrently, so those must be safe for concurrent use. An
// Agent is reusable, not single-use, and holds no resources: there is
// nothing to close.
//
// Ownership: the tools, AgentTools, handoffs, guardrails, and output type an
// Agent registers are copied when the option is built, so assigning to the
// caller's object afterwards does not change the Agent. Their targets
// (Agents and AgentRefs) are shared. Hosted tools and model settings are
// copied deeply. Accessors return copies of the slices and of the objects
// they hold, so no accessor returns storage the caller could use to change
// the Agent.
//
// Create Agents with [New]. The zero value is not valid: its accessors
// return zero values, and using it (or a nil *Agent, whose methods panic) as
// the target of [HandoffTo] or [NewAgentTool], or as the Agent of a Run,
// fails with an error matching [ErrInvalid] or the target's own
// sentinel.
//
// # Inspecting an Agent
//
// Use ID, Name, Model, and Info for identity and model selection. Instructions
// and InstructionsFunc return the configured instructions. Settings returns
// a copy of the model settings, and OutputType describes structured output.
// Tools, AgentTools, and Handoffs list operations in registration order.
// Tool, AgentTool, and Handoff look up an operation by model-visible name.
// HostedTools lists provider-owned tools. InputGuardrails and OutputGuardrails
// list the configured guardrails.
type Agent = agentimpl.Agent

// Option configures an Agent during [New]. Options are applied once,
// in order, by New; an option holds no state that applying it changes,
// so one value may be reused for several Agents and from several goroutines
// (immutable). A nil option makes New fail with [ErrInvalid].
type Option = agentimpl.Option

// New constructs a validated Agent. A model must be supplied with
// [WithModel]. If no ID is supplied with [WithID], a unique runtime ID
// is generated. New never contacts a model provider, performs no I/O,
// and takes no context.
//
// Every error matches [ErrInvalid] with errors.Is; invalid model
// settings, and a tool choice naming no operation of the Agent, also match
// [model.ErrInvalidSettings]. A failed New returns a nil Agent and
// binds no [Ref]. A nil option is an error, a nil or empty slice of
// registered values is valid and registers nothing.
func New(name string, opts ...Option) (*Agent, error) {
	return agentimpl.New(name, opts...)
}

// WithHandoffs registers handoffs the model may request. It may be given
// more than once; handoffs accumulate in order and are presented to the
// model after the Agent's function tools. The slice and the *Handoff values
// are copied when the option is built, so later changes to them do not
// affect the Agent; the target Agent or ref is shared.
//
// Nil handoffs, handoffs with a nil target, ref, or option, and refs with an
// empty name are rejected with [ErrInvalid]. [New] also rejects invalid
// or duplicate operation names, and names equal to one of the Agent's tool
// names. Targets referenced through a [Ref] must be constructed before
// a Run that can reach them starts. See [HandoffToRef] for a cycle example.
func WithHandoffs(handoffs ...*Handoff) Option {
	return agentimpl.WithHandoffs(handoffs...)
}

// WithRef binds ref to the Agent being constructed, so that handoffs
// declared with [HandoffToRef] before this Agent existed resolve to it. The
// Agent's name must equal the ref's name. Binding happens only if [New]
// succeeds; a ref binds exactly once, and binding an already-bound ref fails
// with [ErrInvalid]. An Agent binds at most one ref; giving WithRef
// more than once fails with [ErrInvalid].
func WithRef(ref *Ref) Option {
	return agentimpl.WithRef(ref)
}

// WithTools registers function tools the model may call. It may be given
// more than once; tools accumulate in order. The slice is copied when
// the option is built, so later changes to it or to the *tool.Function values
// do not affect the Agent. Nil or
// zero-value tools and duplicate names (across all WithTools calls) are
// rejected with [ErrInvalid].
func WithTools(tools ...*tool.Function) Option {
	return agentimpl.WithTools(tools...)
}

// WithAgentTools registers AgentTools the model may call to delegate a task
// to another Agent and continue with its answer. It may be given more than
// once; AgentTools accumulate in order and are presented to the model after
// the Agent's function tools and before its handoffs. The slice is copied
// when the option is built, so later changes to it or to the *AgentTool
// values do not affect the Agent.
//
// Nil or zero-value AgentTools are rejected with [ErrInvalid].
// [New] also rejects an AgentTool name that duplicates another
// AgentTool, a function tool, or a handoff of the same Agent. Targets
// referenced through a [Ref] must be constructed before a Run that can
// reach them starts; see [NewAgentToolRef].
func WithAgentTools(tools ...*AgentTool) Option {
	return agentimpl.WithAgentTools(tools...)
}

// WithHostedTools registers tools that the model provider's service runs
// itself; see [model.HostedTool]. It may be given more than once; hosted tools
// accumulate in order. They are copied deeply, including each Config, so
// later changes to the arguments do not affect the Agent.
//
// Hosted tools are not operations: they have no handler and no name, so
// they never conflict with tools, AgentTools, or handoffs, and several of
// the same type are allowed. A hosted tool without a provider or a type, or
// with a configuration that is not a JSON object, is rejected with
// [ErrInvalid]. Whether the Runner's provider supports a hosted tool is
// checked when a Run starts, not here.
func WithHostedTools(tools ...model.HostedTool) Option {
	return agentimpl.WithHostedTools(tools...)
}

// WithOutputType declares the Agent's typed final answer. The model
// receives its schema in [model.Request.Output], and a final answer of this
// Agent completes a Run only if it satisfies the output type; see
// [output.TypeOf]. Without it, the Agent answers in plain text.
//
// A nil or zero-value output.Type, or giving WithOutputType more than once,
// fails with [ErrInvalid]. Agents with and without output types are
// the same Go type and may hand off to, or call as AgentTools, each other.
// The output.Type is copied when the option is built.
func WithOutputType(t *output.Type) Option {
	return agentimpl.WithOutputType(t)
}

// WithInputGuardrails registers input guardrails, which check the input of
// every execution this Agent starts: a Run, or a nested AgentTool execution.
// They do not run when a handoff transfers control to this Agent. It may be
// given more than once; guardrails accumulate in order and are evaluated in
// that order, blocking ones before the first model invocation and parallel
// ones ([guardrail.WithParallel]) alongside it.
//
// The slice and the guardrails are copied when the option is built, so later
// changes to the caller's values do not reach the Agent. Nil or zero-value guardrails and two input
// guardrails with the same name fail with [ErrInvalid].
func WithInputGuardrails(gs ...*guardrail.Input) Option {
	return agentimpl.WithInputGuardrails(gs...)
}

// WithOutputGuardrails registers output guardrails, which check the final
// answer whenever this Agent produces one, after any structured validation
// and before the answer is recorded. It may be given more than once;
// guardrails accumulate and are evaluated in order. The slice and the guardrails
// are copied when the option is built.
//
// Nil or zero-value guardrails, two output guardrails with the same name,
// and a guardrail whose type cannot receive this Agent's final value (see
// [guardrail.OutputOf]) fail with [ErrInvalid].
func WithOutputGuardrails(gs ...*guardrail.Output) Option {
	return agentimpl.WithOutputGuardrails(gs...)
}

// WithHooks registers lifecycle hooks that observe only events
// concerning this Agent: its activations, model invocations, tool calls, and
// final answers, and handoffs to it. Repeated options accumulate in order.
// The slice is copied when the option is built, so later changes to it have
// no effect. The Hooks structs are copied, but the functions they
// hold are shared with the caller and, being callbacks, must be safe for
// concurrent use by concurrent Runs of the Agent. See [hooks.Hooks].
func WithHooks(h ...hooks.Hooks) Option {
	return agentimpl.WithHooks(h...)
}

// WithModelSettings sets the Agent's model settings; see [model.Settings].
// Fields the Agent sets override the Runner's defaults
// (runner.WithDefaultModelSettings). Given more than once, a later option
// overrides the fields it sets and keeps the others. The settings are copied
// deeply (pointers, maps, and raw JSON included) when the option is built, so
// later changes to the caller's value have no effect, and every model request gets its own copy.
//
// Invalid settings, and a [model.ToolChoiceTool] naming an operation the Agent
// does not have, are rejected with [model.ErrInvalidSettings].
func WithModelSettings(settings model.Settings) Option {
	return agentimpl.WithModelSettings(settings)
}

// WithID sets an explicit, application-defined Agent identity.
// The ID must not be empty or consist only of whitespace; otherwise
// [New] fails with [ErrInvalid].
func WithID(id runinfo.AgentID) Option {
	return agentimpl.WithID(id)
}

// WithModel sets the model identifier passed to the model.Provider.
// The identifier must not be empty or consist only of whitespace; otherwise
// [New] fails with [ErrInvalid].
func WithModel(modelName string) Option {
	return agentimpl.WithModel(modelName)
}

// WithInstructions sets static instructions sent with every model request.
// Instructions may be empty. Given more than once, the last text wins. It
// cannot be combined with [WithInstructionsFunc]; that fails [New] with
// [ErrInvalid].
func WithInstructions(text string) Option {
	return agentimpl.WithInstructions(text)
}
