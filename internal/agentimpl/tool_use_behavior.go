package agentimpl

import (
	"context"
	"fmt"
	"slices"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

type ToolUseBehavior struct {
	mode  toolUseMode
	names []string
	fn    func(context.Context, ToolResultsInput) (ToolUseDecision, error)
}

type toolUseMode uint8

const (
	toolUseRunLLMAgain toolUseMode = iota
	toolUseStopOnFirst
	toolUseStopAt
	toolUseCustom
)

func RunLLMAgain() ToolUseBehavior { return ToolUseBehavior{} }

func StopOnFirstTool() ToolUseBehavior { return ToolUseBehavior{mode: toolUseStopOnFirst} }

func StopAtTools(names ...string) ToolUseBehavior {
	return ToolUseBehavior{mode: toolUseStopAt, names: slices.Clone(names)}
}

func ToolsToFinalOutput(fn func(ctx context.Context, in ToolResultsInput) (ToolUseDecision, error)) ToolUseBehavior {
	return ToolUseBehavior{mode: toolUseCustom, fn: fn}
}

type ToolResultsInput struct {
	// Agent describes the Agent whose tool calls ran.
	Agent runinfo.AgentInfo
	// Results are the batch's calls and results, in call order.
	Results []ToolCallResult
}

type ToolCallResult struct {
	Call     items.FunctionCall
	Result   items.FunctionResult
	ToolType tool.Type
}

type ToolUseDecision struct {
	// Final ends the execution with Output as its final text.
	Final bool
	// Output is the final text; it is used only when Final is set.
	Output string
}

func WithToolUseBehavior(b ToolUseBehavior) Option {
	return func(c *agentConfig) error {
		if c.toolUseSet {
			return fmt.Errorf("agents: %w: WithToolUseBehavior given more than once", ErrInvalid)
		}
		c.toolUseSet = true
		c.toolUse = b
		return nil
	}
}

// checkToolUseBehavior validates b against the Agent's operations.
func checkToolUseBehavior(b ToolUseBehavior, tools map[string]*tool.Function, agentTools map[string]*AgentTool, handoffs map[string]*handoff) error {
	switch b.mode {
	case toolUseCustom:
		if b.fn == nil {
			return fmt.Errorf("agents: %w: tool use behavior function is nil", ErrInvalid)
		}
	case toolUseStopAt:
		if len(b.names) == 0 {
			return fmt.Errorf("agents: %w: StopAtTools needs at least one tool name", ErrInvalid)
		}
		seen := make(map[string]bool, len(b.names))
		for i, n := range b.names {
			name := errfmt.Truncate(n, tool.MaxNameLen)
			switch {
			case n == "":
				return fmt.Errorf("agents: %w: StopAtTools name %d is empty", ErrInvalid, i)
			case seen[n]:
				return fmt.Errorf("agents: %w: StopAtTools name %q is repeated", ErrInvalid, name)
			}
			seen[n] = true
			if _, ok := tools[n]; ok {
				continue
			}
			if _, ok := agentTools[n]; ok {
				continue
			}
			if _, ok := handoffs[n]; ok {
				return fmt.Errorf("agents: %w: StopAtTools name %q is a handoff, not a tool", ErrInvalid, name)
			}
			return fmt.Errorf("agents: %w: StopAtTools name %q is not a tool of the agent", ErrInvalid, name)
		}
	}
	return nil
}

// pick returns the first non-error result, in call order, that the built-in
// behavior b accepts.
func (b ToolUseBehavior) pick(results []ToolCallResult) (ToolCallResult, bool) {
	for _, r := range results {
		if r.Result.IsError {
			continue
		}
		if b.mode == toolUseStopAt && !slices.Contains(b.names, r.Call.Name) {
			continue
		}
		return r, true
	}
	return ToolCallResult{}, false
}
