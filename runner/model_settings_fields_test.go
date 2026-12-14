package runner

import (
	"context"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func TestExtraHeadersInvalidOnAgent(t *testing.T) {
	if _, err := agent.New("a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{ExtraHeaders: map[string]string{"X-Trace": "a\nb"}})); !errors.Is(err, agent.ErrInvalid) && !errors.Is(err, model.ErrInvalidSettings) {
		t.Fatalf("agent: err = %v", err)
	}
}

func TestExtraHeadersAcrossLayers(t *testing.T) {
	fake := faketest.New(text("ok"))
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(model.Settings{ExtraHeaders: map[string]string{"A": "runner", "B": "runner"}}))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{ExtraHeaders: map[string]string{"B": "agent", "C": "agent"}}))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), OverrideModelSettings(model.Settings{ExtraHeaders: map[string]string{"C": "run"}})); err != nil {
		t.Fatal(err)
	}
	h := fake.Requests()[0].Settings.ExtraHeaders
	if h["A"] != "runner" || h["B"] != "agent" || h["C"] != "run" {
		t.Fatalf("headers = %v", h)
	}
}
