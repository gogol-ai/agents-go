package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/items"
)

// messageParts validates msg and returns an independent copy of its parts,
// or nil when it has none. An invalid part fails with [ErrInvalidInput]
// naming the part by index, never its content.
func messageParts(msg items.Message) ([]items.ContentPart, error) {
	if reason := items.PartsError(msg.Parts); reason != "" {
		return nil, fmt.Errorf("agents: %w: %s", ErrInvalidInput, reason)
	}
	return items.CloneParts(msg.Parts), nil
}
