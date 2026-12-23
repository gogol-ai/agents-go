package runner

import (
	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/tool"
)

// resolvedTool is the tool an Agent has under a name: exactly one of its
// fields is set.
type resolvedTool struct {
	function  *tool.Function
	agentTool *agent.AgentTool
}

// resolveTool returns ag's function tool or AgentTool named name, or false
// when it has neither. It is the only place that tells the kinds of tools
// apart by name. Handoffs are not tools (see classifyCalls), and whether the
// tool is enabled for the request is the caller's to check.
func resolveTool(ag *agent.Agent, name string) (resolvedTool, bool) {
	if t, ok := ag.Tool(name); ok {
		return resolvedTool{function: t}, true
	}
	if t, ok := ag.AgentTool(name); ok {
		return resolvedTool{agentTool: t}, true
	}
	return resolvedTool{}, false
}

// toolType reports the kind of the tool.
func (t resolvedTool) toolType() tool.Type {
	if t.agentTool != nil {
		return tool.TypeAgent
	}
	return tool.TypeFunction
}
