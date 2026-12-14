package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// ErrInterrupted reports a Run that stopped before a tool batch because
// calls in it need approval. The concrete error is an [*InterruptedError]
// carrying the pending requests and the [RunState] to continue from. It is
// returned instead of an [agent.Result]: a paused Run has no answer yet.
var ErrInterrupted = errors.New("run interrupted for approval")

// ErrInvalidRunState reports a [RunState] that cannot be used: one that is
// consumed, that fails the loading rules ([RunState.UnmarshalJSON]), or that
// does not fit the Agents it is resumed with.
var ErrInvalidRunState = errors.New("invalid run state")

// ErrRunStateTooLarge reports a [RunState] whose JSON exceeds
// [MaxRunStateBytes]. [RunState.MarshalJSON] returns it alone, since the
// state is still valid and can be resumed in the same process;
// [RunState.UnmarshalJSON] returns it together with [ErrInvalidRunState].
var ErrRunStateTooLarge = errors.New("run state too large")

// ErrUndecidedApproval reports a resume of a [RunState] in which a pending
// call has neither been approved nor rejected.
var ErrUndecidedApproval = errors.New("tool call awaits a decision")

// ErrUnsupportedApproval reports that an Agent which can run inside a nested
// AgentTool execution has a tool or AgentTool with an [tool.ApprovalPolicy]. The
// Run fails before any model call: nested executions cannot pause. A policy
// on the AgentTool that starts the nested execution is allowed.
var ErrUnsupportedApproval = errors.New("unsupported approval")

// ApprovalRequestedEvent reports a tool call that waits for approval. A
// streaming Run that pauses emits one per pending call, in call order, and
// then ends its stream with the [*InterruptedError]. Application API.
type ApprovalRequestedEvent struct {
	// AgentID identifies the Agent whose model asked for the call.
	AgentID runinfo.AgentID
	// Request is the pending call. It is an independent copy: its Arguments
	// belong to the consumer and share no memory with [InterruptedError.Pending]
	// or the paused [RunState].
	Request tool.ApprovalRequest
}

func (ApprovalRequestedEvent) isStreamEvent() {}

// needsApproval evaluates the policies of a validated batch, in call order,
// and reports which calls need approval. It fails the Run on the first policy
// failure; cancellation takes precedence.
func (e toolExecutor) needsApproval(ctx context.Context, prepared []preparedCall, state *runState) ([]bool, error) {
	needs := make([]bool, len(prepared))
	for i, p := range prepared {
		if p.skipped() {
			continue
		}
		policy := p.approval
		if policy == nil {
			continue
		}
		in := tool.ApprovalInput{
			ExecutionInfo: state.execInfo(state.current),
			CallID:        p.call.ID,
			Tool:          p.call.Name,
			ToolType:      p.toolType(),
			Arguments:     bytes.Clone(p.call.Arguments),
		}
		ok, err := callRecovered(func() (bool, error) { return policy(ctx, in) })
		if cerr := cancelled(ctx, "during approval check"); cerr != nil {
			return nil, cerr
		}
		if err != nil {
			return nil, &tool.ApprovalCheckError{CallID: p.call.ID, Tool: p.call.Name, Err: panicCause(err)}
		}
		needs[i] = ok
	}
	return needs, nil
}

// hasApproval reports whether a has a tool or AgentTool with an approval
// policy.
func hasApproval(a *agent.Agent) bool {
	for _, t := range a.Tools() {
		if t.Approval() != nil {
			return true
		}
	}
	for _, t := range a.AgentTools() {
		if agentimpl.AgentToolApproval(t) != nil {
			return true
		}
	}
	return false
}

// checkNestedApprovals fails with ErrUnsupportedApproval if an Agent that
// can run inside a nested AgentTool execution has an approval policy. visited
// holds every Agent reachable from the Run's starting Agent.
func checkNestedApprovals(visited map[*agent.Agent]struct{}) error {
	var starts []*agent.Agent
	for a := range visited {
		for _, t := range a.AgentTools() {
			starts = append(starts, t.Target())
		}
	}
	for _, a := range reachableAgents(starts, true) {
		if hasApproval(a) {
			return fmt.Errorf("agents: %w: agent %q can run in a nested AgentTool execution and has a tool with an approval policy",
				ErrUnsupportedApproval, errfmt.Truncate(a.Name(), errfmt.MaxKindInError))
		}
	}
	return nil
}

// rejectionOutput is the model-visible output of a rejected call: JSON with
// the reason, or a fixed generic message.
func rejectionOutput(reason string) string {
	if reason == "" {
		reason = "tool call was not approved"
	}
	b, err := json.Marshal(map[string]string{"error": reason})
	if err != nil {
		return `{"error":"tool call was not approved"}`
	}
	return string(b)
}
