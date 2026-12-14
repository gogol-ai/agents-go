package runner

import (
	"bytes"
	"context"
	"encoding/json"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/items"
)

// decideToolUse consults the current Agent's behavior on a recorded batch.
// It reports the final text and true when the execution ends.
func (s *runState) decideToolUse(ctx context.Context, results []agent.ToolCallResult) (string, bool, error) {
	a := s.current
	b := agentimpl.ToolUse(a)
	if fn := agentimpl.ToolUseFunc(b); fn != nil {
		in := agent.ToolResultsInput{Agent: a.Info(), Results: cloneToolCallResults(results)}
		d, err := callRecovered(func() (agent.ToolUseDecision, error) { return fn(ctx, in) })
		if cerr := cancelled(ctx, "during tool use behavior"); cerr != nil {
			return "", false, cerr
		}
		if err != nil {
			return "", false, &agent.ToolUseBehaviorError{AgentID: a.ID(), Err: panicCause(err)}
		}
		if !d.Final {
			return "", false, nil
		}
		return d.Output, true, nil
	}
	r, ok := agentimpl.PickToolResult(b, results)
	if !ok {
		return "", false, nil
	}
	return toolFinalText(a, r.Result.Output), true, nil
}

// toolFinalText derives the final text of agent from a tool output chosen
// by a built-in behavior: a structured Agent keeps the JSON text unchanged;
// a text Agent decodes a JSON string and keeps any other JSON text.
func toolFinalText(ag *agent.Agent, output string) string {
	if ag.OutputType() != nil {
		return output
	}
	// A JSON null would also decode into a string, so only a string qualifies.
	t := bytes.TrimSpace([]byte(output))
	var s string
	if len(t) > 0 && t[0] == '"' && json.Unmarshal(t, &s) == nil {
		return s
	}
	return output
}

func cloneToolCallResults(rs []agent.ToolCallResult) []agent.ToolCallResult {
	out := make([]agent.ToolCallResult, len(rs))
	for i, r := range rs {
		r.Call = items.CloneCall(r.Call)
		r.Result = items.CloneResult(r.Result)
		out[i] = r
	}
	return out
}
