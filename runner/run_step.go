package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
)

// stepKind is the internal transition produced by one execution turn.
type stepKind uint8

// The zero stepKind is deliberately not a valid transition, so a zero
// stepResult is rejected by validateStep rather than treated as continue.
const (
	// stepContinue requests tool execution followed by another model turn.
	stepContinue stepKind = iota + 1
	// stepHandoff transfers control to another agent.
	stepHandoff
	// stepCompleted ends the run with a final output.
	stepCompleted
)

func (k stepKind) String() string {
	switch k {
	case stepContinue:
		return "continue"
	case stepHandoff:
		return "handoff"
	case stepCompleted:
		return "completed"
	default:
		return fmt.Sprintf("stepKind(%d)", uint8(k))
	}
}

// stepResult is the outcome of one execution turn.
type stepResult struct {
	kind stepKind
	// output is the final text of a completed step.
	output string
	// final is the history item of a completed step's answer, or nil when
	// the step was built by a test seam; the loop then makes one from
	// output.
	final *items.Item
	// value is the accepted final value of a completed step: the decoded
	// answer for a structured Agent, or output for a text Agent. A nil value
	// stands for output, and only for a text Agent.
	value any
	// outputChecked reports that the output guardrails of the completing
	// Agent passed.
	outputChecked bool
	// calls are the function calls of a continue step, in order.
	calls []items.FunctionCall
	// items are the model outputs of a continue or handoff step (assistant
	// text and calls) to record in history, in order.
	items []items.Item
	// handoffCall and handoff are the accepted request and the registered
	// handoff it names, set only for a handoff step.
	handoffCall *items.FunctionCall
	handoff     agent.HandoffView
	// handoffArgs is the decoded input of a handoff with typed input.
	handoffArgs any
	// responseID is the ID of the model response the step came from, or
	// empty when the provider gave none (or the step was built by a test
	// seam).
	responseID string
	// rejected is the error of the model's own final answer that the output
	// type rejected, set only by a model turn, with items holding that
	// response's outputs in order. It is what a corrective retry is made
	// from.
	rejected *output.Error
	// recoverable is the error a RecoveryHandler may recover from, set by
	// the SDK where it raised that error: at turn admission, for a refusal,
	// and for a final answer the output type rejected. The loop compares it
	// by identity with the step's error, so an error of the same type that
	// came from elsewhere (a provider, a hook, a filter, a guardrail, a
	// nested Run), wrapped or not, is never recovered from.
	recoverable error
}

// validateStep accepts only transitions the execution loop can currently
// handle. Reserved and unknown kinds are rejected explicitly.
func validateStep(s stepResult) error {
	switch s.kind {
	case stepCompleted:
		if len(s.calls) > 0 || s.handoff != (agent.HandoffView{}) || s.handoffCall != nil {
			return fmt.Errorf("agents: %w: completed step must not carry tool calls", ErrInvalidStep)
		}
		return nil
	case stepContinue:
		if s.output != "" {
			return fmt.Errorf("agents: %w: continue step must not carry output", ErrInvalidStep)
		}
		if len(s.calls) == 0 {
			return fmt.Errorf("agents: %w: continue step has no tool calls", ErrInvalidStep)
		}
		if s.handoff != (agent.HandoffView{}) || s.handoffCall != nil {
			return fmt.Errorf("agents: %w: continue step must not carry a handoff", ErrInvalidStep)
		}
		return nil
	case stepHandoff:
		if s.handoffCall == nil || s.handoff == (agent.HandoffView{}) {
			return fmt.Errorf("agents: %w: handoff step has no call or target", ErrInvalidStep)
		}
		if s.output != "" || len(s.calls) > 0 {
			return fmt.Errorf("agents: %w: handoff step must not carry output or tool calls", ErrInvalidStep)
		}
		return nil
	default:
		return fmt.Errorf("agents: %w: unknown transition %s", ErrInvalidStep, s.kind)
	}
}
