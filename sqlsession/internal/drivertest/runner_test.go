package drivertest

import (
	"context"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// echoProvider answers every request with "reply <n>" and records requests.
type echoProvider struct {
	mu       sync.Mutex
	requests []model.Request
}

func (p *echoProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.requests = append(p.requests, req)
	text := "reply " + string(rune('0'+len(p.requests)))
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

// TestRunnerAcrossStores continues a conversation with a second Store value,
// as a second process would.
func TestRunnerAcrossStores(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		storeA, db, prefix := newStore(t, b)
		id := newID(t)
		provider := &echoProvider{}
		r, err := runner.New(runner.WithProvider(provider))
		if err != nil {
			t.Fatal(err)
		}
		ag, err := agent.New("assistant", agent.WithModel("m"))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := r.Run(bg, ag, items.UserMessage("first"), runner.WithSession(mustSession(t, storeA, id))); err != nil {
			t.Fatalf("first Run: %v", err)
		}
		storeB := mustStore(t, db, b.dialect, prefix)
		res, err := r.Run(bg, ag, items.UserMessage("second"), runner.WithSession(mustSession(t, storeB, id)))
		if err != nil {
			t.Fatalf("second Run: %v", err)
		}
		if res.FinalOutput != "reply 2" {
			t.Errorf("final output %q", res.FinalOutput)
		}
		if got := texts(provider.requests[1].Items); got != "first,reply 1,second" {
			t.Errorf("second request items = %q, want first,reply 1,second", got)
		}
		if got := texts(load(t, mustSession(t, storeB, id)).Items); got != "first,reply 1,second,reply 2" {
			t.Errorf("stored history = %q", got)
		}
	})
}
