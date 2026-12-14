package runner

import (
	"bytes"
	"fmt"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// validateSessionHistory checks loaded items before any model call and
// returns a call registry in which every loaded call is accepted and
// completed. Messages identify item positions only, never content.
func validateSessionHistory(list []items.Item) (map[string]*invocationRecord, error) {
	return validateHistory(list, session.ErrInvalidHistory, "")
}

// validateHistory applies the Session history rules to items, wrapping
// sentinel and prefixing each reason with what: loaded Session history is
// the store's fault, a [items.Message.History] the caller's.
func validateHistory(list []items.Item, sentinel error, what string) (map[string]*invocationRecord, error) {
	reg := make(map[string]*invocationRecord)
	pending := 0
	for i, it := range list {
		if reason := items.ShapeError(it); reason != "" {
			return nil, fmt.Errorf("agents: %w: %sitem %d: %s", sentinel, what, i, reason)
		}
		switch it.Kind {
		case items.ItemToolCall:
			if _, dup := reg[it.ToolCall.ID]; dup {
				return nil, fmt.Errorf("agents: %w: %sitem %d repeats an earlier call ID", sentinel, what, i)
			}
			reg[it.ToolCall.ID] = &invocationRecord{name: it.ToolCall.Name, arguments: bytes.Clone(it.ToolCall.Arguments)}
			pending++
		case items.ItemToolResult:
			rec, ok := reg[it.ToolResult.CallID]
			if !ok || rec.completed {
				return nil, fmt.Errorf("agents: %w: %sitem %d is a tool result that answers no earlier pending call",
					sentinel, what, i)
			}
			rec.completed = true
			pending--
		}
	}
	if pending > 0 {
		return nil, fmt.Errorf("agents: %w: %s%d tool call(s) have no result", sentinel, what, pending)
	}
	return reg, nil
}
