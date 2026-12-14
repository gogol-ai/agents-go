package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/model"
)

// checkHostedTools fails with ErrUnsupportedHostedTool when p does not
// support one of a's hosted tools. The error names the Agent and the tool's
// provider and type, never its configuration.
func checkHostedTools(p model.Provider, a *agent.Agent) error {
	if len(a.HostedTools()) == 0 {
		return nil
	}
	hp, _ := p.(model.HostedToolProvider)
	for _, t := range a.HostedTools() {
		if hp == nil || !hp.SupportsHostedTool(model.CloneHostedTool(t)) {
			return fmt.Errorf("agents: %w: agent %q declares hosted tool %q of provider %q",
				ErrUnsupportedHostedTool, errfmt.Truncate(a.Name(), errfmt.MaxKindInError),
				errfmt.Truncate(t.Type, errfmt.MaxKindInError), errfmt.Truncate(t.Provider, errfmt.MaxKindInError))
		}
	}
	return nil
}
