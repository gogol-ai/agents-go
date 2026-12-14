package runner

import (
	"context"

	"github.com/gogol-ai/agents-go/agent"
)

// resolveInstructions returns the current Agent's instructions for the next
// model request: its static text, or the result of its function.
func (s *runState) resolveInstructions(ctx context.Context) (string, error) {
	a := s.current
	if a.InstructionsFunc() == nil {
		return a.Instructions(), nil
	}
	in := agent.InstructionsInput{ExecutionInfo: s.execInfo(a)}
	text, err := callRecovered(func() (string, error) { return a.InstructionsFunc()(ctx, in) })
	if cerr := cancelled(ctx, "during instructions"); cerr != nil {
		return "", cerr
	}
	if err != nil {
		return "", &agent.InstructionsError{AgentID: a.ID(), Err: panicCause(err)}
	}
	return text, nil
}
