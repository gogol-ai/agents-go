package agentimpl

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/tool"
)

type Handoff struct {
	agentTarget
	cfg handoffConfig
}

type HandoffOption func(*handoffConfig)

// handoffConfig holds the optional, application-supplied handoff metadata.
// A nil field keeps the default; values are validated by New.
type handoffConfig struct {
	name        *string
	description *string
	isEnabled   tool.IsEnabledFunc
	// callback runs when the handoff is taken; parameters and decode are
	// set for typed input. filter rewrites the destination's history.
	callback   handoffCallbackFunc
	parameters json.RawMessage
	decode     func(json.RawMessage) (any, error)
	filter     HandoffInputFilter
	// optErr is the first invalid option, including a nil one, reported by
	// WithHandoffs.
	optErr error
}

func HandoffTo(target *Agent, opts ...HandoffOption) *Handoff {
	return newHandoff(&Handoff{agentTarget: agentTarget{agent: target}}, opts)
}

func HandoffToRef(ref *Ref, opts ...HandoffOption) *Handoff {
	return newHandoff(&Handoff{agentTarget: agentTarget{ref: ref}}, opts)
}

// errNilHandoffOption records a nil HandoffOption.
var errNilHandoffOption = errors.New("nil option")

func newHandoff(h *Handoff, opts []HandoffOption) *Handoff {
	for _, opt := range opts {
		if opt == nil {
			h.cfg.setOptErr(errNilHandoffOption)
			continue
		}
		opt(&h.cfg)
	}
	return h
}

func WithHandoffName(name string) HandoffOption {
	return func(c *handoffConfig) {
		c.name = &name
	}
}

func WithHandoffDescription(text string) HandoffOption {
	return func(c *handoffConfig) {
		c.description = &text
	}
}

// agentTarget is the target of a Handoff or an AgentTool: an Agent that was
// already constructed, or a Ref bound to one later.
type agentTarget struct {
	agent *Agent
	ref   *Ref
}

// hasTarget reports whether an Agent or a ref was supplied.
func (t agentTarget) hasTarget() bool { return t.agent != nil || t.ref != nil }

// targetName is the name of the target as known at construction.
func (t agentTarget) targetName() string {
	if t.agent != nil {
		return t.agent.name
	}
	return t.ref.name
}

// resolve returns the target Agent, or nil if the ref is not bound yet.
func (t agentTarget) resolve() *Agent {
	if t.agent != nil {
		return t.agent
	}
	return t.ref.Agent()
}

type Ref struct {
	name  string
	agent atomic.Pointer[Agent]
}

func NewRef(name string) *Ref {
	return &Ref{name: name}
}

// Name returns the name of the Agent the ref refers to. It never changes.
func (r *Ref) Name() string { return r.name }

// Agent returns the bound Agent, or nil if no Agent has been constructed
// with [WithRef] for this ref yet. The Agent is shared, not copied; it is
// immutable. Once non-nil, the result never changes.
func (r *Ref) Agent() *Agent { return r.agent.Load() }

// bind sets the ref's target. It fails if the ref is already bound.
func (r *Ref) bind(a *Agent) error {
	if !r.agent.CompareAndSwap(nil, a) {
		return fmt.Errorf("agents: %w: agent ref %q is already bound", ErrInvalid, errfmt.Truncate(r.name, errfmt.MaxKindInError))
	}
	return nil
}

// handoffNamePrefix prefixes default handoff operation names.
const handoffNamePrefix = "transfer_to_"

// handoffParameters is the argument schema of every handoff: an empty object.
const handoffParameters = `{"type":"object","properties":{},"additionalProperties":false}`

// defaultHandoffName derives "transfer_to_" + snake_case(agentName); see
// snakeCaseName.
func defaultHandoffName(agentName string) (string, error) {
	base := snakeCaseName(agentName)
	if base == "" {
		return "", fmt.Errorf("agents: %w: cannot derive a handoff name from agent name %q; set one with WithHandoffName",
			ErrInvalid, errfmt.Truncate(agentName, errfmt.MaxKindInError))
	}
	name := handoffNamePrefix + base
	if len(name) > tool.MaxNameLen {
		return "", fmt.Errorf("agents: %w: derived handoff name for agent %q exceeds %d characters; set one with WithHandoffName",
			ErrInvalid, errfmt.Truncate(agentName, errfmt.MaxKindInError), tool.MaxNameLen)
	}
	return name, nil
}

// snakeCaseName is the name transform shared by default handoff and
// AgentTool names: ASCII letters are lowercased, ASCII digits kept, every run
// of other characters becomes a single '_', and leading and trailing '_' are
// trimmed. It returns "" when nothing remains.
func snakeCaseName(agentName string) string {
	var b strings.Builder
	pendingSep := false
	for _, c := range agentName {
		switch {
		case c >= 'a' && c <= 'z', c >= '0' && c <= '9':
		case c >= 'A' && c <= 'Z':
			c += 'a' - 'A'
		default:
			pendingSep = true
			continue
		}
		if pendingSep && b.Len() > 0 {
			b.WriteByte('_')
		}
		pendingSep = false
		b.WriteRune(c)
	}
	return b.String()
}

// defaultHandoffDescription returns the default model-visible description.
func defaultHandoffDescription(agentName string) string {
	return "Handoff to the " + agentName + " agent to handle the request."
}

// handoff is a validated handoff registered on an Agent.
type handoff struct {
	name        string
	description string
	target      *Handoff
}

// newRegisteredHandoff resolves the name and description of h.
func newRegisteredHandoff(h *Handoff) (*handoff, error) {
	var name string
	if h.cfg.name == nil {
		var err error
		if name, err = defaultHandoffName(h.targetName()); err != nil {
			return nil, err
		}
	} else if name = *h.cfg.name; validateToolName(name) != nil {
		return nil, fmt.Errorf("agents: %w: handoff name %q is invalid; it must match ^[a-zA-Z0-9_-]{1,64}$",
			ErrInvalid, errfmt.Truncate(name, errfmt.MaxKindInError))
	}
	var desc string
	if h.cfg.description == nil {
		desc = defaultHandoffDescription(h.targetName())
	} else if desc = *h.cfg.description; strings.TrimSpace(desc) == "" {
		return nil, fmt.Errorf("agents: %w: handoff %q: description must not be empty", ErrInvalid, name)
	}
	return &handoff{name: name, description: desc, target: h}, nil
}

// validateToolName checks a model-visible tool or handoff name.
func validateToolName(name string) error {
	return errfmt.ValidateName(tool.ErrInvalidTool, "tool name", name, tool.MaxNameLen)
}
