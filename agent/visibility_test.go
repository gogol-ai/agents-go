package agent_test

import (
	"reflect"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
)

func TestRunnerAccessIsNotInPublicMethodSets(t *testing.T) {
	tests := []struct {
		typ     reflect.Type
		private []string
	}{
		{reflect.TypeFor[*agent.Agent](), []string{"NumHooks", "Hook", "HasEnablement", "ToolUse"}},
		{reflect.TypeFor[*agent.AgentTool](), []string{"MaxTurns", "Approval", "Guards", "IsEnabled", "Extractor"}},
		{reflect.TypeFor[*agent.ToolUseBehavior](), []string{"Func", "Pick"}},
	}
	for _, tt := range tests {
		for _, name := range tt.private {
			if _, ok := tt.typ.MethodByName(name); ok {
				t.Errorf("%s exposes Runner method %s", tt.typ, name)
			}
		}
	}
}
