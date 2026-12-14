package runner

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func mustAgent(t *testing.T, name string, opts ...agent.Option) *agent.Agent {
	t.Helper()
	a, err := agent.New(name, opts...)
	if err != nil {
		t.Fatalf("agent.New: %v", err)
	}
	return a
}

func TestAgentIdentityStableAcrossRuns(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	id := a.ID()
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		return faketest.TextResponse("ok"), nil
	})
	r1 := mustRunner(t, WithProvider(fake))
	r2 := mustRunner(t, WithProvider(fake))
	for _, r := range []*Runner{r1, r2, r1} {
		res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
		if err != nil {
			t.Fatal(err)
		}
		if res.AgentID != id || a.ID() != id {
			t.Fatalf("identity changed: result %q, agent %q, want %q", res.AgentID, a.ID(), id)
		}
	}
	if a.Name() != "a" || a.Model() != "m" || a.Instructions() != "" {
		t.Fatalf("agent configuration modified by runs: %+v", a)
	}
}

func TestAgentConcurrentReuse(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInstructions("sys"))
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model != "m" || req.Instructions != "sys" {
			return model.Response{}, errors.New("inconsistent agent configuration")
		}
		return faketest.TextResponse(req.Items[0].Text), nil
	})
	r1 := mustRunner(t, WithProvider(fake))
	r2 := mustRunner(t, WithProvider(fake))

	var wg sync.WaitGroup
	for i := range 50 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r := r1
			if i%2 == 1 {
				r = r2
			}
			_ = a.ID()
			_ = a.Name()
			if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}
