package agent

import "github.com/gogol-ai/agents-go/internal/agentimpl"

// Handoff declares that an Agent may transfer control of a Run to a target
// Agent. Create Handoffs with [HandoffTo] or [HandoffToRef] and register them
// with [WithHandoffs].
//
// The model sees each handoff as a callable operation, by default named
// "transfer_to_<snake_case_target_name>". When the model calls it with an
// empty JSON object as arguments (or arguments matching the input schema of
// [WithHandoffInputFor] / [WithHandoffInputOf]), the Run continues with the
// target Agent, which receives the full conversation history unless
// [WithHandoffInputFilter] rewrites it. Control never returns to the
// previous Agent automatically.
//
// A Handoff is application API. Concurrency: conditionally safe. It is
// immutable and may be shared by several Agents, but its callback, input
// filter, and enablement function are called by concurrent Runs concurrently
// and must be safe for that. It is not single-use and holds no resources. The
// target Agent or Ref is shared, not copied. The zero value is not
// valid: [WithHandoffs] rejects a zero-value or nil *Handoff with
// [ErrInvalid].
//
// When the model calls the handoff, the same Run continues with the
// destination Agent's model, instructions, tools, and handoffs, and the full
// conversation history, followed by the handoff call and a correlated result
// {"assistant":"<destination name>"}. A handoff keeps the current execution's
// local turn counter: a valid handoff on the last turn records the transfer
// and switches Agent, and the destination is refused when it needs another
// model invocation.
//
// Taking a handoff runs, in order: the callback ([WithHandoffCallback]), the
// recording of the transfer and its stream events, the hooks.Hooks.OnHandoff
// hooks, the input filter ([WithHandoffInputFilter]), and the destination's
// start hooks and first request.
type Handoff = agentimpl.Handoff

// HandoffOption customizes a [Handoff]. Options are applied once, immediately,
// by [HandoffTo] or [HandoffToRef]; an invalid or nil option is not reported
// there but recorded and returned by [WithHandoffs] as an [ErrInvalid].
// An option holds no state that applying it changes, so it may be reused
// for several Handoffs and from several goroutines (immutable).
type HandoffOption = agentimpl.HandoffOption

// HandoffTo declares a handoff to target, an Agent that has already been
// constructed. Use [HandoffToRef] to refer to an Agent constructed later,
// for example to build a cycle. A nil target or a nil option is rejected by
// [WithHandoffs] with [ErrInvalid], not here. The target is shared, not
// copied. HandoffTo does no I/O and takes no context.
func HandoffTo(target *Agent, opts ...HandoffOption) *Handoff {
	return agentimpl.HandoffTo(target, opts...)
}

// HandoffToRef declares a handoff to the Agent that ref is bound to. The
// target may be constructed after the Agent declaring the handoff, which
// allows Agents to hand off to each other in cycles:
//
//	billingRef := agent.NewRef("Billing")
//	triage, _ := agent.New("Triage", agent.WithModel("m"),
//		agent.WithHandoffs(agent.HandoffToRef(billingRef)))
//	billing, _ := agent.New("Billing", agent.WithModel("m"),
//		agent.WithRef(billingRef),
//		agent.WithHandoffs(agent.HandoffTo(triage)))
//
// The target must be constructed (binding ref) before running: a Run fails
// with [ErrInvalidHandoff], before calling the model, if any handoff
// reachable from its starting Agent refers to an unbound ref. A nil ref or a
// nil option is rejected by [WithHandoffs] with [ErrInvalid], not here.
// The ref is shared, not copied.
func HandoffToRef(ref *Ref, opts ...HandoffOption) *Handoff {
	return agentimpl.HandoffToRef(ref, opts...)
}

// WithHandoffName sets the model-visible operation name, replacing the
// default "transfer_to_<snake_case_target_name>". The name must match
// ^[a-zA-Z0-9_-]{1,64}$; this is checked by [New]. If given more than
// once, the last value wins.
func WithHandoffName(name string) HandoffOption {
	return agentimpl.WithHandoffName(name)
}

// WithHandoffDescription sets the model-visible description, replacing the
// default "Handoff to the <name> agent to handle the request.". The text
// must not be empty or only whitespace; this is checked by [New]. If
// given more than once, the last value wins.
func WithHandoffDescription(text string) HandoffOption {
	return agentimpl.WithHandoffDescription(text)
}

// Ref is a named, set-once forward reference to an Agent. It lets a
// handoff target an Agent that is constructed later, so Agents can refer to
// each other in cycles while remaining immutable.
//
// A ref is bound by passing it to [WithRef] when constructing the Agent with
// the same name. It binds exactly once and never changes afterwards.
//
// A Ref is application API. Concurrency: concurrent-safe; the binding
// is published atomically, so any goroutine may read the ref while another
// goroutine constructs the Agent. It is shared by pointer by everything that
// refers to it, is not single-use, and holds no resources. Create one with
// [NewRef]; the zero value is an unbound ref with an empty name, which
// is rejected wherever it is used, and methods on a nil *Ref panic.
type Ref = agentimpl.Ref

// NewRef returns an unbound reference to the Agent that will be named
// name. An empty name is rejected when the ref is used.
func NewRef(name string) *Ref {
	return agentimpl.NewRef(name)
}
