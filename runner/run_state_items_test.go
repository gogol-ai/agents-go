package runner

import (
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
)

func TestItemKindValidation(t *testing.T) {
	for _, k := range []items.Kind{items.ItemUser, items.ItemAssistant} {
		if err := validateItem(items.Item{Kind: k}); err != nil {
			t.Errorf("kind %q rejected: %v", k, err)
		}
	}
	for _, k := range []items.Kind{"", "system", "tool"} {
		if err := validateItem(items.Item{Kind: k}); !errors.Is(err, ErrInvalidStep) {
			t.Errorf("kind %q: err = %v, want rejection", k, err)
		}
	}
}

func TestRunStateRejectsUnsupportedItem(t *testing.T) {
	s := newRunState(mustAgent(t, "a", agent.WithModel("m")), "hi")
	if err := s.appendItem(items.Item{Kind: "tool"}); err == nil {
		t.Fatal("unsupported item appended")
	}
	if len(s.items) != 1 {
		t.Fatalf("history changed after rejected append: %+v", s.items)
	}
}

func TestSnapshotItemsIsolation(t *testing.T) {
	s := newRunState(mustAgent(t, "a", agent.WithModel("m")), "first")
	if err := s.appendItem(items.Item{Kind: items.ItemAssistant, Text: ""}); err != nil {
		t.Fatal(err)
	}
	req := s.modelRequest("")
	if len(req.Items) != 2 || !faketest.SameItem(req.Items[0], items.Item{Kind: items.ItemUser, Text: "first"}) || !faketest.SameItem(req.Items[1], items.Item{Kind: items.ItemAssistant, Text: ""}) {
		t.Fatalf("unexpected ordered snapshot: %+v", req.Items)
	}

	// Provider-side mutation and append must not reach run state.
	req.Items[0].Text = "mutated"
	_ = append(req.Items, items.Item{Kind: items.ItemUser, Text: "appended"})
	if s.items[0].Text != "first" || len(s.items) != 2 {
		t.Fatalf("run state affected by snapshot mutation: %+v", s.items)
	}
	// And growing state must not reach a prior snapshot.
	if err := s.appendItem(items.Item{Kind: items.ItemUser, Text: "later"}); err != nil {
		t.Fatal(err)
	}
	if len(req.Items) != 2 {
		t.Fatalf("snapshot affected by later state change")
	}
}
