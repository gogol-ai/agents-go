package agentimpl

import (
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/output"
)

// TestConstructorNamesInErrors pins the constructor names that
// configuration errors give for a value not built by its constructor: the
// qualified names of the current packages, with the sentinel unchanged.
func TestConstructorNamesInErrors(t *testing.T) {
	newAgent := func(opts ...Option) error {
		_, err := New("a", append([]Option{WithModel("m")}, opts...)...)
		return err
	}
	_, agentToolErr := NewAgentTool(&Agent{})
	tests := []struct {
		name string
		err  error
		is   error
		want string
	}{
		{"handoff target", newAgent(WithHandoffs(HandoffTo(&Agent{}))), ErrInvalid, "handoff 0 target was not created with agent.New"},
		{"agent tool target", agentToolErr, ErrInvalidAgentTool, "target agent was not created with agent.New"},
		{"agent tool", newAgent(WithAgentTools(&AgentTool{})), ErrInvalid, "agent tool 0 is nil or was not created with agent.NewAgentTool"},
		{"output type", newAgent(WithOutputType(&output.Type{})), ErrInvalid, "output type is nil or was not created with output.TypeOf or output.TypeFor"},
		{"input guardrail", newAgent(WithInputGuardrails(&guardrail.Input{})), ErrInvalid, "input guardrail 0 is nil or was not created with guardrail.NewInput"},
		{"output guardrail", newAgent(WithOutputGuardrails(&guardrail.Output{})), ErrInvalid, "output guardrail 0 is nil or was not created with guardrail.OutputOf"},
		{"zero agent", (&Agent{}).validate(), ErrInvalid, "agent was not created with agent.New"},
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
