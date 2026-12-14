package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/clone"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/errfmt"
)

// WithRunInputGuardrails registers input guardrails that check the input of
// every Run of the Runner, in addition to the starting Agent's own: within
// each group (blocking, then parallel, see [guardrail.WithParallel]) they run
// after the Agent's, in registration order. They run once per Run, at its
// start; neither a handoff nor a nested AgentTool execution runs them.
// Outcomes are reported in [agent.Result.Guardrails] with the starting Agent's
// ID. It may be given more than once; guardrails accumulate in order. The
// slice and the guardrails are copied when the option is built; their
// functions run concurrently in concurrent Runs.
//
// Nil or zero-value guardrails and two Runner input guardrails with the same
// name fail [New] with [ErrInvalidConfig]. A Run whose reachable
// Agents have an input guardrail of the same name fails with
// [guardrail.ErrInvalid] before any I/O.
func WithRunInputGuardrails(gs ...*guardrail.Input) Option {
	gs = clone.All(gs)
	return func(c *runnerConfig) error {
		for i, g := range gs {
			if !g.Valid() {
				return fmt.Errorf("agents: %w: run input guardrail %d is nil or was not created with guardrail.NewInput", ErrInvalidConfig, i)
			}
			for _, prev := range c.inputGuardrails {
				if prev.Name() == g.Name() {
					return fmt.Errorf("agents: %w: duplicate run input guardrail name %q", ErrInvalidConfig, g.Name())
				}
			}
			c.inputGuardrails = append(c.inputGuardrails, g)
		}
		return nil
	}
}

// WithRunOutputGuardrails registers output guardrails that check the final
// answer of every Run of the Runner, whichever Agent produces it, after that
// Agent's own output guardrails and before the answer is recorded. Nested
// AgentTool executions do not run them. It may be given more than once;
// guardrails accumulate in order. Copying and sharing are as for
// [WithRunInputGuardrails].
//
// Nil or zero-value guardrails and two Runner output guardrails with the
// same name fail [New] with [ErrInvalidConfig]. Before any I/O,
// a Run fails with [guardrail.ErrInvalid] when a guardrail's type cannot
// receive the final value of an Agent that can finish the Run (the starting
// Agent or one reachable from it through handoffs), or when a reachable
// Agent has an output guardrail of the same name. Declare the guardrail for
// any ([guardrail.OutputOf][any]) to accept every Agent.
func WithRunOutputGuardrails(gs ...*guardrail.Output) Option {
	gs = clone.All(gs)
	return func(c *runnerConfig) error {
		for i, g := range gs {
			if !g.Valid() {
				return fmt.Errorf("agents: %w: run output guardrail %d is nil or was not created with guardrail.OutputOf", ErrInvalidConfig, i)
			}
			for _, prev := range c.outputGuardrails {
				if prev.Name() == g.Name() {
					return fmt.Errorf("agents: %w: duplicate run output guardrail name %q", ErrInvalidConfig, g.Name())
				}
			}
			c.outputGuardrails = append(c.outputGuardrails, g)
		}
		return nil
	}
}

// checkRunGuardrails checks the Runner's guardrails against the Agents a Run
// starting at start can reach. validateAgentGraph has already checked that
// every reference resolves.
func (r *executor) checkRunGuardrails(start *agent.Agent) error {
	if len(r.inputGuardrails) == 0 && len(r.outputGuardrails) == 0 {
		return nil
	}
	finishers := reachable(start, false)
	for _, a := range reachable(start, true) {
		for _, g := range a.InputGuardrails() {
			if hasInputGuardrail(r.inputGuardrails, g.Name()) {
				return fmt.Errorf("agents: %w: run input guardrail %q has the name of an input guardrail of agent %q",
					guardrail.ErrInvalid, g.Name(), errfmt.Truncate(a.Name(), errfmt.MaxKindInError))
			}
		}
		for _, g := range a.OutputGuardrails() {
			if hasOutputGuardrail(r.outputGuardrails, g.Name()) {
				return fmt.Errorf("agents: %w: run output guardrail %q has the name of an output guardrail of agent %q",
					guardrail.ErrInvalid, g.Name(), errfmt.Truncate(a.Name(), errfmt.MaxKindInError))
			}
		}
	}
	for _, a := range finishers {
		for _, g := range r.outputGuardrails {
			if !a.AcceptsOutputGuardrail(g) {
				final := "string"
				if a.OutputType() != nil {
					final = a.OutputType().GoType().String()
				}
				return fmt.Errorf("agents: %w: run output guardrail %q accepts %s, but agent %q can finish the run with %s",
					guardrail.ErrInvalid, g.Name(), g.ValueType(), errfmt.Truncate(a.Name(), errfmt.MaxKindInError), final)
			}
		}
	}
	return nil
}

// reachable lists start and the Agents reachable from it through handoffs
// and, when agentTools is set, AgentTools, in breadth-first order. Unbound
// references are skipped.
func reachable(start *agent.Agent, agentTools bool) []*agent.Agent {
	visited := map[*agent.Agent]struct{}{start: {}}
	order := []*agent.Agent{start}
	add := func(next *agent.Agent) {
		if next != nil {
			if _, seen := visited[next]; !seen {
				visited[next] = struct{}{}
				order = append(order, next)
			}
		}
	}
	for i := 0; i < len(order); i++ {
		a := order[i]
		for _, h := range a.Handoffs() {
			add(h.Target())
		}
		if agentTools {
			for _, t := range a.AgentTools() {
				add(t.Target())
			}
		}
	}
	return order
}

func hasInputGuardrail(gs []*guardrail.Input, name string) bool {
	for _, g := range gs {
		if g.Name() == name {
			return true
		}
	}
	return false
}

func hasOutputGuardrail(gs []*guardrail.Output, name string) bool {
	for _, g := range gs {
		if g.Name() == name {
			return true
		}
	}
	return false
}
