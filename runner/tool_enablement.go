package runner

import (
	"context"

	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/tool"
)

// resolveEnabled calls the enablement functions of the current Agent's
// operations, in request order, and records the names of the disabled ones
// for this request. The set stays nil when nothing is disabled.
func (s *runState) resolveEnabled(ctx context.Context) error {
	s.disabled = nil
	a := s.current
	if !agentimpl.HasEnablement(a) {
		return nil
	}
	check := func(name string, fn tool.IsEnabledFunc) error {
		if fn == nil {
			return nil
		}
		in := tool.IsEnabledInput{ExecutionInfo: s.execInfo(a), Name: name}
		ok, err := callRecovered(func() (bool, error) { return fn(ctx, in) })
		if cerr := cancelled(ctx, "during tool enablement"); cerr != nil {
			return cerr
		}
		if err != nil {
			return &IsEnabledError{AgentID: a.ID(), Name: name, Err: panicCause(err)}
		}
		if !ok {
			if s.disabled == nil {
				s.disabled = make(map[string]struct{})
			}
			s.disabled[name] = struct{}{}
		}
		return nil
	}
	for _, t := range a.Tools() {
		if err := check(t.Name(), t.IsEnabled()); err != nil {
			return err
		}
	}
	for _, t := range a.AgentTools() {
		if err := check(t.Name(), agentimpl.AgentToolIsEnabled(t)); err != nil {
			return err
		}
	}
	for _, h := range a.Handoffs() {
		if err := check(h.Name(), h.IsEnabled()); err != nil {
			return err
		}
	}
	return nil
}

// isDisabled reports whether the operation name was disabled for the
// current request.
func (s *runState) isDisabled(name string) bool {
	_, ok := s.disabled[name]
	return ok
}
