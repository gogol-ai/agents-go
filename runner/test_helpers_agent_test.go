package runner

import (
	"encoding/json"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// mustAgentTool builds an AgentTool or fails the test.
func mustAgentTool(t *testing.T, target *agent.Agent, opts ...agent.AgentToolOption) *agent.AgentTool {
	t.Helper()
	at, err := agent.NewAgentTool(target, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return at
}

// atcall is an AgentTool call with {"input": input} as arguments.
func atcall(id, name, input string) items.FunctionCall {
	args, _ := json.Marshal(map[string]string{"input": input})
	return items.FunctionCall{ID: id, Name: name, Arguments: args}
}

// mustTool returns a trivial function tool named name.
func mustTool(t *testing.T, name string) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`), noopHandler)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

// agentToolParams and handoffParams are the model-visible argument schemas
// of every AgentTool and of a handoff without typed input.
const (
	agentToolParams = `{"type":"object","properties":{"input":{"type":"string","description":"The task for the agent."}},"required":["input"],"additionalProperties":false}`
	handoffParams   = `{"type":"object","properties":{},"additionalProperties":false}`
)
