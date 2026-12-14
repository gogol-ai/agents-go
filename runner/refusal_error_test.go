package runner

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/model"
)

func TestRefusalError(t *testing.T) {
	err := fmt.Errorf("wrapped: %w", &RefusalError{Refusal: "SECRET-REFUSAL"})
	if !errors.Is(err, ErrModelRefusal) {
		t.Fatal("errors.Is(ErrModelRefusal) failed")
	}
	var re *RefusalError
	if !errors.As(err, &re) || re.Refusal != "SECRET-REFUSAL" {
		t.Fatalf("errors.As: %+v", re)
	}
	if strings.Contains(err.Error(), "SECRET") || !strings.HasPrefix(re.Error(), "agents: ") {
		t.Fatalf("message = %q", err.Error())
	}
	for _, other := range []error{model.ErrInvalidResponse, model.ErrUnsupportedAction, ErrAgentToolFailed} {
		if errors.Is(err, other) {
			t.Fatalf("refusal matches %v", other)
		}
	}
}
