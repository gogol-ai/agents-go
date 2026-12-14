package runner

import (
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/items"
)

func TestValidateItem(t *testing.T) {
	if err := validateItem(items.Item{Kind: items.ItemAssistant, Text: "hi"}); err != nil {
		t.Fatalf("valid item: %v", err)
	}
	err := validateItem(items.Item{})
	if !errors.Is(err, ErrInvalidStep) {
		t.Fatalf("empty item: err = %v, want ErrInvalidStep", err)
	}
}
