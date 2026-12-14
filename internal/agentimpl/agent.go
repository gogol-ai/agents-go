package agentimpl

import (
	"crypto/rand"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/clone"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

type Agent struct {
	id           runinfo.AgentID
	name         string
	model        string
	instructions string
	// instructionsFunc, when set, computes the instructions of every model
	// request instead of instructions, which is then empty.
	instructionsFunc InstructionsFunc

	// tools is the registered tool set in registration order; toolIndex maps
	// names to tools. Both are built once in New and only read after.
	tools     []*tool.Function
	toolIndex map[string]*tool.Function

	// agentTools is the registered AgentTool set in registration order;
	// agentToolIndex maps names to AgentTools. Function tools, AgentTools,
	// and handoffs share one operation namespace, checked in New.
	agentTools     []*AgentTool
	agentToolIndex map[string]*AgentTool

	// handoffs is the registered handoff set in registration order;
	// handoffIndex maps operation names to handoffs. Both are built once in
	// New and only read after.
	handoffs     []*handoff
	handoffIndex map[string]*handoff

	// hostedTools are the provider-hosted tools in registration order, as
	// private copies. They are not operations and have no names.
	hostedTools []model.HostedTool

	// outputType declares the typed final answer; nil means plain text.
	outputType *output.Type

	// inputGuardrails and outputGuardrails are in registration order.
	inputGuardrails  []*guardrail.Input
	outputGuardrails []*guardrail.Output

	// hooks are the Agent-level lifecycle hooks, in registration order.
	hooks []hooks.Hooks

	// settings are the Agent's own model settings, a private copy.
	settings model.Settings

	// toolUse decides what follows a batch of the Agent's tool calls.
	toolUse ToolUseBehavior

	// hasEnablement reports that at least one operation has an
	// is-enabled function, so requests must evaluate them.
	hasEnablement bool
}

type Option func(*agentConfig) error

// agentConfig is the private, mutable configuration assembled by options
// before the immutable Agent is built.
type agentConfig struct {
	id           runinfo.AgentID
	model        string
	instructions string
	tools        []*tool.Function
	agentTools   []*AgentTool
	hostedTools  []model.HostedTool
	handoffs     []*Handoff
	ref          *Ref
	outputType   *output.Type

	inputGuardrails  []*guardrail.Input
	outputGuardrails []*guardrail.Output

	hooks []hooks.Hooks

	settings model.Settings

	toolUse    ToolUseBehavior
	toolUseSet bool

	instructionsSet  bool
	instructionsFunc InstructionsFunc
}

func New(name string, opts ...Option) (*Agent, error) {
	if strings.TrimSpace(name) == "" {
		return nil, fmt.Errorf("agents: %w: name must not be empty", ErrInvalid)
	}

	var cfg agentConfig
	if err := errfmt.ApplyOptions(&cfg, opts, ErrInvalid, ""); err != nil {
		return nil, err
	}

	if strings.TrimSpace(cfg.model) == "" {
		return nil, fmt.Errorf("agents: %w: model must be set with WithModel", ErrInvalid)
	}
	if cfg.id == "" {
		cfg.id = newAgentID()
	}

	var index map[string]*tool.Function
	if len(cfg.tools) > 0 {
		index = make(map[string]*tool.Function, len(cfg.tools))
		for _, t := range cfg.tools {
			if _, dup := index[t.Name()]; dup {
				return nil, fmt.Errorf("agents: %w: duplicate tool name %q", ErrInvalid, t.Name())
			}
			index[t.Name()] = t
		}
	}

	agentToolIndex, err := registerAgentTools(cfg.agentTools, index)
	if err != nil {
		return nil, err
	}
	handoffs, handoffIndex, err := registerHandoffs(cfg.handoffs, index, agentToolIndex)
	if err != nil {
		return nil, err
	}
	if err := checkGuardrails(cfg); err != nil {
		return nil, err
	}
	if err := checkToolUseBehavior(cfg.toolUse, index, agentToolIndex, handoffIndex); err != nil {
		return nil, err
	}
	if c := cfg.settings.ToolChoice; c.Mode() == model.ToolChoiceModeTool {
		_, isTool := index[c.Name()]
		_, isAgentTool := agentToolIndex[c.Name()]
		_, isHandoff := handoffIndex[c.Name()]
		if !isTool && !isAgentTool && !isHandoff {
			return nil, fmt.Errorf("agents: %w: %w: tool choice %q is not an operation of the agent",
				ErrInvalid, model.ErrInvalidSettings, errfmt.Truncate(c.Name(), errfmt.MaxKindInError))
		}
	}
	if cfg.ref != nil && cfg.ref.name != name {
		return nil, fmt.Errorf("agents: %w: agent ref %q does not match agent name %q",
			ErrInvalid, errfmt.Truncate(cfg.ref.name, errfmt.MaxKindInError), errfmt.Truncate(name, errfmt.MaxKindInError))
	}

	a := &Agent{
		id:               cfg.id,
		name:             name,
		model:            cfg.model,
		instructions:     cfg.instructions,
		instructionsFunc: cfg.instructionsFunc,
		tools:            cfg.tools,
		toolIndex:        index,
		agentTools:       cfg.agentTools,
		agentToolIndex:   agentToolIndex,
		handoffs:         handoffs,
		handoffIndex:     handoffIndex,
		hostedTools:      cfg.hostedTools,
		outputType:       cfg.outputType,

		inputGuardrails:  cfg.inputGuardrails,
		outputGuardrails: cfg.outputGuardrails,

		hooks: slices.Clone(cfg.hooks),

		settings: model.CloneSettings(cfg.settings),

		toolUse: cfg.toolUse,
	}
	a.hasEnablement = hasEnablement(a)
	// Binding is the last step, so a failed construction never binds a ref.
	if cfg.ref != nil {
		if err := cfg.ref.bind(a); err != nil {
			return nil, err
		}
	}
	return a, nil
}

// registerAgentTools indexes AgentTools by name and checks that every name is
// unique among AgentTools and distinct from the Agent's function tool names.
func registerAgentTools(ts []*AgentTool, tools map[string]*tool.Function) (map[string]*AgentTool, error) {
	if len(ts) == 0 {
		return nil, nil
	}
	index := make(map[string]*AgentTool, len(ts))
	for _, t := range ts {
		if _, dup := index[t.name]; dup {
			return nil, fmt.Errorf("agents: %w: duplicate agent tool name %q; set distinct names with WithAgentToolName",
				ErrInvalid, t.name)
		}
		if _, dup := tools[t.name]; dup {
			return nil, fmt.Errorf("agents: %w: agent tool name %q is also a tool name", ErrInvalid, t.name)
		}
		index[t.name] = t
	}
	return index, nil
}

// registerHandoffs resolves names and descriptions and checks that every
// operation name is unique across handoffs, the Agent's function tools, and
// its AgentTools.
func registerHandoffs(hs []*Handoff, tools map[string]*tool.Function, agentTools map[string]*AgentTool) ([]*handoff, map[string]*handoff, error) {
	if len(hs) == 0 {
		return nil, nil, nil
	}
	list := make([]*handoff, 0, len(hs))
	index := make(map[string]*handoff, len(hs))
	for _, h := range hs {
		rh, err := newRegisteredHandoff(h)
		if err != nil {
			return nil, nil, err
		}
		if _, dup := index[rh.name]; dup {
			return nil, nil, fmt.Errorf("agents: %w: duplicate handoff name %q; set distinct names with WithHandoffName",
				ErrInvalid, rh.name)
		}
		if _, dup := tools[rh.name]; dup {
			return nil, nil, fmt.Errorf("agents: %w: handoff name %q is also a tool name", ErrInvalid, rh.name)
		}
		if _, dup := agentTools[rh.name]; dup {
			return nil, nil, fmt.Errorf("agents: %w: handoff name %q is also an agent tool name", ErrInvalid, rh.name)
		}
		index[rh.name] = rh
		list = append(list, rh)
	}
	return list, index, nil
}

func WithHandoffs(handoffs ...*Handoff) Option {
	handoffs = clone.All(handoffs)
	return func(c *agentConfig) error {
		for i, h := range handoffs {
			switch {
			case h == nil:
				return fmt.Errorf("agents: %w: handoff %d is nil", ErrInvalid, i)
			case h.cfg.optErr == errNilHandoffOption:
				return fmt.Errorf("agents: %w: handoff %d has a nil option", ErrInvalid, i)
			case h.cfg.optErr != nil:
				if errors.Is(h.cfg.optErr, ErrInvalid) {
					return fmt.Errorf("agents: handoff %d: %w", i, h.cfg.optErr)
				}
				return fmt.Errorf("agents: %w: handoff %d: %w", ErrInvalid, i, h.cfg.optErr)
			case !h.hasTarget():
				return fmt.Errorf("agents: %w: handoff %d has no target", ErrInvalid, i)
			case h.agent != nil:
				if err := h.agent.validate(); err != nil {
					return fmt.Errorf("agents: %w: handoff %d target was not created with agent.New", ErrInvalid, i)
				}
			case strings.TrimSpace(h.ref.name) == "":
				return fmt.Errorf("agents: %w: handoff %d refers to an agent ref with an empty name", ErrInvalid, i)
			}
		}
		c.handoffs = append(c.handoffs, handoffs...)
		return nil
	}
}

func WithRef(ref *Ref) Option {
	return func(c *agentConfig) error {
		if ref == nil {
			return fmt.Errorf("agents: %w: agent ref is nil", ErrInvalid)
		}
		if c.ref != nil {
			return fmt.Errorf("agents: %w: WithRef given more than once", ErrInvalid)
		}
		if ref.Agent() != nil {
			return fmt.Errorf("agents: %w: agent ref %q is already bound", ErrInvalid, errfmt.Truncate(ref.name, errfmt.MaxKindInError))
		}
		c.ref = ref
		return nil
	}
}

func WithTools(tools ...*tool.Function) Option {
	tools = clone.All(tools)
	return func(c *agentConfig) error {
		for i, t := range tools {
			if !t.Valid() {
				return fmt.Errorf("agents: %w: tool %d is nil or was not created with FunctionToolOf", ErrInvalid, i)
			}
		}
		c.tools = append(c.tools, tools...)
		return nil
	}
}

func WithAgentTools(tools ...*AgentTool) Option {
	tools = clone.All(tools)
	return func(c *agentConfig) error {
		for i, t := range tools {
			if !t.valid() {
				return fmt.Errorf("agents: %w: agent tool %d is nil or was not created with agent.NewAgentTool", ErrInvalid, i)
			}
		}
		c.agentTools = append(c.agentTools, tools...)
		return nil
	}
}

func WithHostedTools(tools ...model.HostedTool) Option {
	tools = model.CloneHostedTools(tools)
	return func(c *agentConfig) error {
		for i, t := range tools {
			if problem := model.HostedToolProblem(t); problem != "" {
				return fmt.Errorf("agents: %w: hosted tool %d %s", ErrInvalid, i, problem)
			}
		}
		c.hostedTools = append(c.hostedTools, model.CloneHostedTools(tools)...)
		return nil
	}
}

// validOutputType reports whether t was built by output.TypeOf or
// output.TypeFor: a nil or zero Type has no Go type.
func validOutputType(t *output.Type) bool { return t != nil && t.GoType() != nil }

func WithOutputType(t *output.Type) Option {
	if t != nil {
		c := *t
		t = &c
	}
	return func(c *agentConfig) error {
		if !validOutputType(t) {
			return fmt.Errorf("agents: %w: output type is nil or was not created with output.TypeOf or output.TypeFor", ErrInvalid)
		}
		if c.outputType != nil {
			return fmt.Errorf("agents: %w: WithOutputType given more than once", ErrInvalid)
		}
		c.outputType = t
		return nil
	}
}

func WithInputGuardrails(gs ...*guardrail.Input) Option {
	gs = clone.All(gs)
	return func(c *agentConfig) error {
		for i, g := range gs {
			if !g.Valid() {
				return fmt.Errorf("agents: %w: input guardrail %d is nil or was not created with guardrail.NewInput", ErrInvalid, i)
			}
		}
		c.inputGuardrails = append(c.inputGuardrails, gs...)
		return nil
	}
}

func WithOutputGuardrails(gs ...*guardrail.Output) Option {
	gs = clone.All(gs)
	return func(c *agentConfig) error {
		for i, g := range gs {
			if !g.Valid() {
				return fmt.Errorf("agents: %w: output guardrail %d is nil or was not created with guardrail.OutputOf", ErrInvalid, i)
			}
		}
		c.outputGuardrails = append(c.outputGuardrails, gs...)
		return nil
	}
}

// checkGuardrails rejects duplicate guardrail names within a kind and output
// guardrails that cannot receive the Agent's final value. It runs after all
// options, so option order does not matter.
func checkGuardrails(cfg agentConfig) error {
	seen := make(map[string]bool, len(cfg.inputGuardrails))
	for _, g := range cfg.inputGuardrails {
		if seen[g.Name()] {
			return fmt.Errorf("agents: %w: duplicate input guardrail name %q", ErrInvalid, g.Name())
		}
		seen[g.Name()] = true
	}
	clear(seen)
	for _, g := range cfg.outputGuardrails {
		if seen[g.Name()] {
			return fmt.Errorf("agents: %w: duplicate output guardrail name %q", ErrInvalid, g.Name())
		}
		seen[g.Name()] = true
		if !guardrailAccepts(g, cfg.outputType) {
			final := "string"
			if cfg.outputType != nil {
				final = cfg.outputType.GoType().String()
			}
			return fmt.Errorf("agents: %w: output guardrail %q accepts %s, but the agent's final value is %s",
				ErrInvalid, g.Name(), g.ValueType(), final)
		}
	}
	return nil
}

func WithHooks(h ...hooks.Hooks) Option {
	h = slices.Clone(h)
	return func(c *agentConfig) error {
		c.hooks = append(c.hooks, h...)
		return nil
	}
}

func WithModelSettings(settings model.Settings) Option {
	settings = model.CloneSettings(settings)
	return func(c *agentConfig) error {
		if err := model.ValidateSettings(settings); err != nil {
			return fmt.Errorf("agents: %w: %w", ErrInvalid, err)
		}
		c.settings = model.MergeSettings(c.settings, model.CloneSettings(settings))
		return nil
	}
}

func WithID(id runinfo.AgentID) Option {
	return func(c *agentConfig) error {
		if strings.TrimSpace(string(id)) == "" {
			return fmt.Errorf("agents: %w: agent ID must not be empty", ErrInvalid)
		}
		c.id = id
		return nil
	}
}

func WithModel(modelName string) Option {
	return func(c *agentConfig) error {
		if strings.TrimSpace(modelName) == "" {
			return fmt.Errorf("agents: %w: model must not be empty", ErrInvalid)
		}
		c.model = modelName
		return nil
	}
}

func WithInstructions(text string) Option {
	return func(c *agentConfig) error {
		if c.instructionsFunc != nil {
			return fmt.Errorf("agents: %w: static instructions and an instructions function are mutually exclusive", ErrInvalid)
		}
		c.instructionsSet = true
		c.instructions = text
		return nil
	}
}

// ID returns the Agent's identity.
func (a *Agent) ID() runinfo.AgentID { return a.id }

// Info returns the description of the Agent that callbacks receive: its ID and
// name, as a value.
func (a *Agent) Info() runinfo.AgentInfo { return runinfo.AgentInfo{ID: a.id, Name: a.name} }

// Name returns the Agent's name.
func (a *Agent) Name() string { return a.name }

// Model returns the Agent's model identifier.
func (a *Agent) Model() string { return a.model }

// Instructions returns the Agent's static instructions, which are empty for
// an Agent with an instructions function (see [Agent.HasInstructionsFunc]).
func (a *Agent) Instructions() string { return a.instructions }

// HostedTools returns a copy of the Agent's hosted tools, in registration
// order, or nil when it has none. The copy includes each tool's Config, so
// the caller owns it and may modify it freely.
func (a *Agent) HostedTools() []model.HostedTool { return model.CloneHostedTools(a.hostedTools) }

// OutputType returns the Agent's declared output type, or nil when the Agent
// answers in plain text. The result is a copy: changing it does not change
// the Agent.
func (a *Agent) OutputType() *output.Type {
	if a.outputType == nil {
		return nil
	}
	c := *a.outputType
	return &c
}

// InputGuardrails returns a copy of the slice of the Agent's input
// guardrails, in order. The guardrails are copies: changing them does not
// change the Agent.
func (a *Agent) InputGuardrails() []*guardrail.Input { return clone.All(a.inputGuardrails) }

// OutputGuardrails returns a copy of the slice of the Agent's output
// guardrails, in order. The guardrails are copies: changing them does not
// change the Agent.
func (a *Agent) OutputGuardrails() []*guardrail.Output { return clone.All(a.outputGuardrails) }

// validate reports whether a is a usable Agent. It rejects nil and
// zero-value Agents that did not come from New.
func (a *Agent) validate() error {
	if a == nil {
		return fmt.Errorf("agents: %w: agent is nil", ErrInvalid)
	}
	if a.id == "" || a.name == "" || a.model == "" {
		return fmt.Errorf("agents: %w: agent was not created with agent.New", ErrInvalid)
	}
	return nil
}

// newAgentID returns a random, process-unique runtime identity.
func newAgentID() runinfo.AgentID {
	return runinfo.AgentID("agent_" + rand.Text())
}

// guardrailAccepts reports whether g can receive the final value of an Agent
// whose output type is ot (nil for text).
func guardrailAccepts(g *guardrail.Output, ot *output.Type) bool {
	src := reflect.TypeFor[string]()
	if ot != nil {
		src = ot.GoType()
	}
	return src.AssignableTo(g.ValueType())
}
