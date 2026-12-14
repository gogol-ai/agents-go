package agent

import (
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/tool"
)

// WithAgentToolIsEnabled makes an AgentTool offered only in model requests
// for which fn returns true. A nil fn, or the option given twice, fails
// construction with [ErrInvalidAgentTool]. fn is shared, not copied; it is
// called before every model request of the Agent that registers the
// AgentTool, from concurrent Runs concurrently, so it must be safe for
// concurrent use and honor ctx. Its error or panic fails the Run with an
// *runner.IsEnabledError (errors.As).
func WithAgentToolIsEnabled(fn tool.IsEnabledFunc) AgentToolOption {
	return agentimpl.WithAgentToolIsEnabled(fn)
}

// WithHandoffIsEnabled makes a handoff offered only in model requests for
// which fn returns true. A nil fn, or the option given twice, is rejected by
// [WithHandoffs] with [ErrInvalid]. Ownership, concurrency, and errors
// at run time are as for [WithAgentToolIsEnabled].
func WithHandoffIsEnabled(fn tool.IsEnabledFunc) HandoffOption {
	return agentimpl.WithHandoffIsEnabled(fn)
}
