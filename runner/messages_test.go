package runner

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
)

// TestConstructorNamesInErrors pins the constructor names in the Runner's
// configuration errors, with the sentinel unchanged.
func TestConstructorNamesInErrors(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	_, zeroRunner := (&Runner{}).Run(context.Background(), ag, items.UserMessage("hi"))
	_, inputGuard := New(WithProvider(faketest.New()), WithRunInputGuardrails(&guardrail.Input{}))
	_, outputGuard := New(WithProvider(faketest.New()), WithRunOutputGuardrails(&guardrail.Output{}))
	_, zeroAgent := mustRunner(t, WithProvider(faketest.New())).Run(context.Background(), &agent.Agent{}, items.UserMessage("hi"))
	tests := []struct {
		name string
		err  error
		is   error
		want string
	}{
		{"zero Runner", zeroRunner, ErrInvalidConfig, "runner was not created with runner.New"},
		{"run input guardrail", inputGuard, ErrInvalidConfig, "run input guardrail 0 is nil or was not created with guardrail.NewInput"},
		{"run output guardrail", outputGuard, ErrInvalidConfig, "run output guardrail 0 is nil or was not created with guardrail.OutputOf"},
		{"zero Agent", zeroAgent, agent.ErrInvalid, "agent was not created with agent.New"},
	}
	for _, tt := range tests {
		if !errors.Is(tt.err, tt.is) {
			t.Errorf("%s: err = %v, want a match for %v", tt.name, tt.err, tt.is)
			continue
		}
		if !strings.Contains(tt.err.Error(), tt.want) {
			t.Errorf("%s: err = %q, want it to contain %q", tt.name, tt.err, tt.want)
		}
	}
}
