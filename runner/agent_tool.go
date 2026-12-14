package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// encodeStructuredAgentToolOutput returns a validated structured final
// answer as the tool result itself, a compact JSON object, and enforces the
// tool output size limit.
func encodeStructuredAgentToolOutput(name, text string) (string, error) {
	var buf bytes.Buffer
	if err := json.Compact(&buf, []byte(text)); err != nil {
		return "", fmt.Errorf("%w: agent tool %q: cannot encode output", tool.ErrResult, name)
	}
	if err := errfmt.OutputSizeError(tool.ErrLimitExceeded, tool.MaxOutputBytes, "agent tool", name, buf.Len()); err != nil {
		return "", err
	}
	return buf.String(), nil
}

// encodeAgentToolOutput serializes a nested final output as a JSON string,
// without HTML escaping, and enforces the tool output size limit.
func encodeAgentToolOutput(name, text string) (string, error) {
	out, err := encodeJSON(text)
	if err != nil {
		return "", fmt.Errorf("%w: agent tool %q: cannot encode output", tool.ErrResult, name)
	}
	if err := errfmt.OutputSizeError(tool.ErrLimitExceeded, tool.MaxOutputBytes, "agent tool", name, len(out)); err != nil {
		return "", err
	}
	return string(out), nil
}

// extractAgentToolOutput computes the tool outcome with t's extractor.
// Cancellation and the size limit are fatal; an extractor failure is a
// handler failure wrapping ErrAgentToolFailed.
func extractAgentToolOutput(ctx context.Context, parent *runState, t *agent.AgentTool, call items.FunctionCall, res *agent.Result) (tool.Outcome, error) {
	in := agent.AgentToolOutputInput{
		ExecutionInfo: parent.execInfo(parent.current),
		Call:          items.CloneCall(call),
		Result:        res,
	}
	text, err := callRecovered(func() (string, error) { return agentimpl.AgentToolExtractor(t)(ctx, in) })
	if cerr := cancelled(ctx, "during agent tool output extraction"); cerr != nil {
		return tool.Outcome{}, cerr
	}
	if err != nil {
		oe := &agent.AgentToolOutputError{Tool: t.Name(), CallID: call.ID, Err: panicCause(err)}
		return tool.Outcome{HandlerErr: fmt.Errorf("%w: %w", ErrAgentToolFailed, oe)}, nil
	}
	if err := errfmt.OutputSizeError(tool.ErrLimitExceeded, tool.MaxOutputBytes, "agent tool", t.Name(), len(text)); err != nil {
		return tool.Outcome{}, err
	}
	return tool.Outcome{Output: text}, nil
}
