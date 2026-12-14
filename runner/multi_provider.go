package runner

import (
	"cmp"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/model"
)

// checkRoute resolves the provider that serves a's model, or fails with
// model.ErrNoRoute naming the Agent and its model. Without a provider (graph
// validation before any Run) there is nothing to check and the result is nil.
func checkRoute(p model.Provider, a *agent.Agent, override string) (model.Provider, error) {
	if p == nil {
		return nil, nil
	}
	name := cmp.Or(override, a.Model())
	leaf, _, err := model.Resolve(p, name)
	if err == nil {
		return leaf, nil
	}
	ag, shown := errfmt.Truncate(a.Name(), errfmt.MaxKindInError), errfmt.Truncate(name, errfmt.MaxKindInError)
	if errors.Is(err, model.ErrNoRoute) {
		return nil, fmt.Errorf("agents: %w: agent %q has model %q", model.ErrNoRoute, ag, shown)
	}
	return nil, fmt.Errorf("agents: %w: agent %q has model %q: %w", model.ErrNoRoute, ag, shown, err)
}
