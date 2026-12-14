package runner

import (
	"context"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
)

// runHandoffCallback checks the accepted handoff call and runs the handoff's
// callback, before anything is recorded.
func (s *runState) runHandoffCallback(ctx context.Context, step stepResult) error {
	h := step.handoff
	callback := h.Callback()
	if callback == nil {
		return nil
	}
	call := *step.handoffCall
	if err := s.checkCall(call); err != nil {
		return err
	}
	to := h.Target()
	if to == nil {
		return fmt.Errorf("agents: %w: handoff %q targets an unbound agent ref", agent.ErrInvalidHandoff, h.Name())
	}
	args := step.handoffArgs
	if args == nil && h.HasTypedInput() {
		// A controlled step carries no decoded value.
		var err error
		if args, err = h.DecodeArgs(&call); err != nil {
			return err
		}
	}
	from := s.current
	in := agent.HandoffCallbackInput{ExecutionInfo: s.execInfo(from), To: to.Info(), Call: items.CloneCall(call)}
	err := callRecoveredErr(func() error { return callback(ctx, in, args) })
	if cerr := cancelled(ctx, "during handoff callback"); cerr != nil {
		return cerr
	}
	return s.handoffError(from, h, agent.HandoffStageCallback, err)
}

// runInputFilter runs the handoff's input filter after the transfer and
// installs its result as the view later requests carry.
func (s *runState) runInputFilter(ctx context.Context, from *agent.Agent, h agent.HandoffView) error {
	fn := h.Filter()
	if fn == nil {
		return nil
	}
	in := agent.HandoffInputData{ExecutionInfo: s.execInfo(from), To: s.current.Info(), History: items.Clone(s.view())}
	var out agent.HandoffInputData
	err := callRecoveredErr(func() error {
		var ferr error
		out, ferr = fn(ctx, in)
		return ferr
	})
	if cerr := cancelled(ctx, "during handoff input filter"); cerr != nil {
		return cerr
	}
	var added map[string]*invocationRecord
	if err == nil {
		added, err = validateHistory(out.History, agent.ErrHandoffFailed, "filtered history ")
	}
	if err != nil {
		return s.handoffError(from, h, agent.HandoffStageInputFilter, err)
	}
	// Calls only the filter's result holds are sent to the model too, so
	// their IDs join the registry and cannot be reused by a later call.
	for id, rec := range added {
		if _, ok := s.invocations[id]; !ok {
			s.invocations[id] = rec
		}
	}
	s.viewed, s.viewPrefix, s.viewFrom = true, items.Clone(out.History), len(s.items)
	// The provider holds the unfiltered history, so the next request sends
	// the filtered one in full and chaining resumes from its response.
	s.chainID, s.chainBase = "", len(s.items)
	return nil
}

func (s *runState) handoffError(from *agent.Agent, h agent.HandoffView, stage agent.HandoffStage, err error) error {
	if err == nil {
		return nil
	}
	return &agent.HandoffError{AgentID: from.ID(), Handoff: h.Name(), Stage: stage, Err: panicCause(err)}
}

// view returns the history the model sees: the filtered prefix of the latest
// filtered handoff followed by the items recorded after it, or every
// recorded item when no filter ran. The result may share storage with
// s.items.
func (s *runState) view() []items.Item {
	if !s.viewed {
		return s.items
	}
	out := make([]items.Item, 0, len(s.viewPrefix)+len(s.items)-s.viewFrom)
	out = append(out, s.viewPrefix...)
	return append(out, s.items[s.viewFrom:]...)
}

// requestItems returns a copy of the items the next request carries.
func (s *runState) requestItems() []items.Item {
	if !s.viewed || s.chainID != "" {
		// Without a view, or once chaining resumed after one, the provider
		// holds everything before chainBase.
		return items.Clone(s.items[s.chainBase:])
	}
	return items.Clone(s.view())
}
