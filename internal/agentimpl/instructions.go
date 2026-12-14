package agentimpl

import (
	"context"
	"fmt"

	"github.com/gogol-ai/agents-go/runinfo"
)

type InstructionsInput struct {
	runinfo.ExecutionInfo
}

type InstructionsFunc func(ctx context.Context, in InstructionsInput) (string, error)

func WithInstructionsFunc(fn InstructionsFunc) Option {
	return func(c *agentConfig) error {
		if fn == nil {
			return fmt.Errorf("agents: %w: instructions function is nil", ErrInvalid)
		}
		if c.instructionsFunc != nil {
			return fmt.Errorf("agents: %w: instructions function given twice", ErrInvalid)
		}
		if c.instructionsSet {
			return fmt.Errorf("agents: %w: static instructions and an instructions function are mutually exclusive", ErrInvalid)
		}
		c.instructionsFunc = fn
		return nil
	}
}

// HasInstructionsFunc reports whether the Agent computes its instructions
// with a function given by [WithInstructionsFunc]. Such an Agent has no
// static instructions.
func (a *Agent) HasInstructionsFunc() bool { return a.instructionsFunc != nil }
