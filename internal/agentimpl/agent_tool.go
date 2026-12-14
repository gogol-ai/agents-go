package agentimpl

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"

	"github.com/gogol-ai/agents-go/internal/clone"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/jsonobject"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

type AgentTool struct {
	agentTarget
	agentToolConfig
}

type AgentToolOption func(*agentToolConfig) error

// agentToolConfig holds the optional, application-supplied metadata. The
// options reject empty values, so an empty field keeps the default.
type agentToolConfig struct {
	name        string
	description string
	maxTurns    int
	isEnabled   tool.IsEnabledFunc
	extractor   AgentToolOutputExtractor
	approval    tool.ApprovalPolicy
	guards      tool.Guards
}

// agentToolParameters is the fixed input schema of every AgentTool.
const agentToolParameters = `{"type":"object","properties":{"input":{"type":"string","description":"The task for the agent."}},"required":["input"],"additionalProperties":false}`

// agentToolInput is the decoded form of AgentTool arguments.
type agentToolInput struct {
	Input string `json:"input"`
}

// The AgentTool argument validator and key plan are compiled once at package
// initialization and only read afterwards.
var (
	agentToolValidator = mustCompileAgentToolSchema()
	agentToolKeys      = jsonobject.NewKeyPlan(reflect.TypeFor[agentToolInput]())
)

func mustCompileAgentToolSchema() *jsonschema.Schema {
	v, err := jsonobject.Compile(jsonobject.Subject{
		Label:    "tool",
		Resource: "tools",
		Sentinel: tool.ErrInvalidTool,
	}, "agent_tool", []byte(agentToolParameters))
	if err != nil {
		panic("agents: invalid built-in agent tool schema: " + err.Error())
	}
	return v
}

func NewAgentTool(target *Agent, opts ...AgentToolOption) (*AgentTool, error) {
	if target == nil {
		return nil, fmt.Errorf("agents: %w: target agent is nil", ErrInvalidAgentTool)
	}
	if err := target.validate(); err != nil {
		return nil, fmt.Errorf("agents: %w: target agent was not created with agent.New", ErrInvalidAgentTool)
	}
	return newAgentTool(&AgentTool{agentTarget: agentTarget{agent: target}}, opts)
}

func NewAgentToolRef(ref *Ref, opts ...AgentToolOption) (*AgentTool, error) {
	if ref == nil {
		return nil, fmt.Errorf("agents: %w: agent ref is nil", ErrInvalidAgentTool)
	}
	if strings.TrimSpace(ref.name) == "" {
		return nil, fmt.Errorf("agents: %w: agent ref has an empty name", ErrInvalidAgentTool)
	}
	return newAgentTool(&AgentTool{agentTarget: agentTarget{ref: ref}}, opts)
}

func newAgentTool(t *AgentTool, opts []AgentToolOption) (*AgentTool, error) {
	cfg := agentToolConfig{}
	if err := errfmt.ApplyOptions(&cfg, opts, ErrInvalidAgentTool, ""); err != nil {
		return nil, err
	}
	if cfg.name == "" {
		name, err := defaultAgentToolName(t.targetName())
		if err != nil {
			return nil, err
		}
		cfg.name = name
	}
	if cfg.description == "" {
		cfg.description = defaultAgentToolDescription(t.targetName())
	}
	t.agentToolConfig = cfg
	return t, nil
}

func WithAgentToolMaxTurns(n int) AgentToolOption {
	return func(c *agentToolConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: agent tool max turns must be greater than zero, got %d", ErrInvalidAgentTool, n)
		}
		c.maxTurns = n
		return nil
	}
}

func WithAgentToolName(name string) AgentToolOption {
	return func(c *agentToolConfig) error {
		if err := validateToolName(name); err != nil {
			return fmt.Errorf("agents: %w: name %q is invalid; it must match ^[a-zA-Z0-9_-]{1,64}$",
				ErrInvalidAgentTool, errfmt.Truncate(name, errfmt.MaxKindInError))
		}
		c.name = name
		return nil
	}
}

func WithAgentToolDescription(text string) AgentToolOption {
	return func(c *agentToolConfig) error {
		if strings.TrimSpace(text) == "" {
			return fmt.Errorf("agents: %w: description must not be empty", ErrInvalidAgentTool)
		}
		c.description = text
		return nil
	}
}

type AgentToolOutputInput struct {
	// ExecutionInfo identifies the calling execution: Agent describes the Agent
	// whose model called the AgentTool, not the AgentTool's target.
	runinfo.ExecutionInfo
	// Call is a copy of the AgentTool call.
	Call items.FunctionCall
	// Result is the nested execution's result. FinalOutput,
	// FinalOutputValue, FinalItem, LastAgent, RootTurns, NewItems, and
	// History describe the nested execution alone. Turns and Usage are the
	// totals of the whole Run so far, because nested executions share the
	// Run's budget.
	Result *Result
}

type AgentToolOutputExtractor func(ctx context.Context, in AgentToolOutputInput) (string, error)

func WithAgentToolOutputExtractor(fn AgentToolOutputExtractor) AgentToolOption {
	return func(c *agentToolConfig) error {
		if fn == nil {
			return fmt.Errorf("agents: %w: output extractor is nil", ErrInvalidAgentTool)
		}
		if c.extractor != nil {
			return fmt.Errorf("agents: %w: output extractor given more than once", ErrInvalidAgentTool)
		}
		c.extractor = fn
		return nil
	}
}

// Name returns the AgentTool's model-visible name (a string; immutable).
func (t *AgentTool) Name() string { return t.name }

// Description returns the AgentTool's model-visible description.
func (t *AgentTool) Description() string { return t.description }

// valid reports whether t came from NewAgentTool or NewAgentToolRef.
func (t *AgentTool) valid() bool {
	return t != nil && t.name != "" && t.hasTarget()
}

// defaultAgentToolName derives snake_case(agentName); see snakeCaseName.
func defaultAgentToolName(agentName string) (string, error) {
	name := snakeCaseName(agentName)
	if name == "" {
		return "", fmt.Errorf("agents: %w: cannot derive a tool name from agent name %q; set one with WithAgentToolName",
			ErrInvalidAgentTool, errfmt.Truncate(agentName, errfmt.MaxKindInError))
	}
	if len(name) > tool.MaxNameLen {
		return "", fmt.Errorf("agents: %w: derived tool name for agent %q exceeds %d characters; set one with WithAgentToolName",
			ErrInvalidAgentTool, errfmt.Truncate(agentName, errfmt.MaxKindInError), tool.MaxNameLen)
	}
	return name, nil
}

// defaultAgentToolDescription returns the default model-visible description.
func defaultAgentToolDescription(agentName string) string {
	return "Delegate a task to the " + agentName + " agent and return its final answer."
}

// DecodeAgentToolArguments validates args, the arguments of a call of an
// AgentTool, against the fixed schema every AgentTool shares (see
// [AgentTool.Parameters]) through the function tool argument pipeline, and
// returns the task input. Failures match [tool.ErrArguments] or
// [tool.ErrLimitExceeded]. It only reads args.
func DecodeAgentToolArguments(args json.RawMessage) (string, error) {
	if len(args) > tool.MaxArgumentsBytes {
		return "", fmt.Errorf("%w: arguments are %d bytes, limit %d",
			tool.ErrLimitExceeded, len(args), tool.MaxArgumentsBytes)
	}
	in, fail := jsonobject.Decode[agentToolInput](agentToolValidator, agentToolKeys, args, "arguments")
	if fail != nil {
		return "", &tool.ArgumentsError{Reason: tool.ArgumentsReason(fail.Reason), Err: fail.Cause}
	}
	return in.Input, nil
}

func WithAgentToolNeedsApproval(policy tool.ApprovalPolicy) AgentToolOption {
	return func(c *agentToolConfig) error {
		if err := tool.CheckApprovalPolicy(policy, c.approval); err != nil {
			return fmt.Errorf("agents: %w: %s", ErrInvalidAgentTool, err)
		}
		c.approval = policy
		return nil
	}
}

func WithAgentToolInputGuardrails(guards ...*tool.InputGuardrail) AgentToolOption {
	guards = clone.All(guards)
	return func(c *agentToolConfig) error {
		return errfmt.InvalidOption(ErrInvalidAgentTool, c.guards.SetIn(guards))
	}
}

func WithAgentToolOutputGuardrails(guards ...*tool.OutputGuardrail) AgentToolOption {
	guards = clone.All(guards)
	return func(c *agentToolConfig) error {
		return errfmt.InvalidOption(ErrInvalidAgentTool, c.guards.SetOut(guards))
	}
}
