package agentimpl

import (
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/runinfo"
)

func TestNewAgentValid(t *testing.T) {
	a := mustAgent(t, "helper",
		WithID("helper-1"),
		WithModel("gpt-test"),
		WithInstructions("be brief"),
	)
	if a.ID() != "helper-1" || a.Name() != "helper" || a.Model() != "gpt-test" || a.Instructions() != "be brief" {
		t.Fatalf("unexpected agent: %+v", a)
	}
}

func TestNewAgentEmptyInstructionsAllowed(t *testing.T) {
	a := mustAgent(t, "a", WithModel("m"))
	if a.Instructions() != "" {
		t.Fatalf("instructions = %q", a.Instructions())
	}
}

func TestNewAgentInvalid(t *testing.T) {
	tests := []struct {
		name  string
		aname string
		opts  []Option
	}{
		{"empty name", "", []Option{WithModel("m")}},
		{"blank name", "  \t", []Option{WithModel("m")}},
		{"missing model", "a", nil},
		{"empty model", "a", []Option{WithModel("")}},
		{"blank model", "a", []Option{WithModel("  ")}},
		{"empty id", "a", []Option{WithModel("m"), WithID("")}},
		{"blank id", "a", []Option{WithModel("m"), WithID(" ")}},
		{"nil option", "a", []Option{WithModel("m"), nil}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, err := New(tt.aname, tt.opts...)
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("err = %v, want ErrInvalid", err)
			}
			if a != nil {
				t.Fatalf("agent = %+v, want nil", a)
			}
		})
	}
}

func TestNewAgentGeneratesUniqueIDs(t *testing.T) {
	seen := map[runinfo.AgentID]bool{}
	for range 100 {
		a := mustAgent(t, "a", WithModel("m"))
		if a.ID() == "" {
			t.Fatal("generated empty ID")
		}
		if seen[a.ID()] {
			t.Fatalf("duplicate ID %q", a.ID())
		}
		seen[a.ID()] = true
	}
}
