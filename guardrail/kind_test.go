package guardrail_test

import (
	"testing"

	"github.com/gogol-ai/agents-go/guardrail"
)

func TestKindString(t *testing.T) {
	tests := []struct {
		kind guardrail.Kind
		want string
	}{
		{guardrail.KindInput, "input"},
		{guardrail.KindOutput, "output"},
		{guardrail.KindToolInput, "tool input"},
		{guardrail.KindToolOutput, "tool output"},
		{0, "GuardrailKind(0)"},
		{99, "GuardrailKind(99)"},
	}
	for _, tt := range tests {
		if got := tt.kind.String(); got != tt.want {
			t.Errorf("Kind(%d).String() = %q, want %q", uint8(tt.kind), got, tt.want)
		}
	}
}

// TestKindValues pins the numeric values: the zero Kind matches no listed
// kind, and the four kinds are distinct and nonzero.
func TestKindValues(t *testing.T) {
	kinds := []guardrail.Kind{guardrail.KindInput, guardrail.KindOutput, guardrail.KindToolInput, guardrail.KindToolOutput}
	seen := map[guardrail.Kind]bool{0: true}
	for _, k := range kinds {
		if seen[k] {
			t.Errorf("kind %d is zero or duplicated", uint8(k))
		}
		seen[k] = true
	}
	if guardrail.KindInput != 1 || guardrail.KindOutput != 2 || guardrail.KindToolInput != 3 || guardrail.KindToolOutput != 4 {
		t.Fatal("guardrail kind values changed")
	}
}
