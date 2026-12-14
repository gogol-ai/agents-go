package agentimpl

import (
	"fmt"

	"github.com/gogol-ai/agents-go/tool"
)

func WithAgentToolIsEnabled(fn tool.IsEnabledFunc) AgentToolOption {
	return func(c *agentToolConfig) error {
		if err := tool.CheckIsEnabled(fn, c.isEnabled); err != nil {
			return fmt.Errorf("agents: %w: %s", ErrInvalidAgentTool, err)
		}
		c.isEnabled = fn
		return nil
	}
}

func WithHandoffIsEnabled(fn tool.IsEnabledFunc) HandoffOption {
	return func(c *handoffConfig) {
		if err := tool.CheckIsEnabled(fn, c.isEnabled); err != nil {
			c.setOptErr(err)
			return
		}
		c.isEnabled = fn
	}
}

// hasEnablement reports whether any operation of a has an is-enabled
// function.
func hasEnablement(a *Agent) bool {
	for _, t := range a.tools {
		if t.IsEnabled() != nil {
			return true
		}
	}
	for _, t := range a.agentTools {
		if t.isEnabled != nil {
			return true
		}
	}
	for _, h := range a.handoffs {
		if h.target.cfg.isEnabled != nil {
			return true
		}
	}
	return false
}
