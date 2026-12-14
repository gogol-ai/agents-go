package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/items"
)

// validateItem checks that an item has exactly the fields its kind requires.
func validateItem(it items.Item) error {
	if reason := items.ShapeError(it); reason != "" {
		return fmt.Errorf("agents: %w: %s", ErrInvalidStep, reason)
	}
	return nil
}
