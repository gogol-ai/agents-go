package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// checkToolContent fails with ErrUnsupportedToolContent when a has a tool
// that returns content and p cannot send it. The error names the Agent and
// the tool, never content.
func checkToolContent(p model.Provider, a *agent.Agent) error {
	var supported, known bool
	for _, t := range a.Tools() {
		if !t.ReturnsContent() {
			continue
		}
		if !known {
			cp, _ := p.(tool.ResultContentProvider)
			supported, known = cp != nil && cp.SupportsToolResultContent(), true
		}
		if !supported {
			return fmt.Errorf("agents: %w: agent %q has tool %q that returns content",
				ErrUnsupportedToolContent, errfmt.Truncate(a.Name(), errfmt.MaxKindInError), errfmt.Truncate(t.Name(), errfmt.MaxKindInError))
		}
	}
	return nil
}
