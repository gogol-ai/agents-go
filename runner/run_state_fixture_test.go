package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"reflect"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/tool"
)

// TestRunStateGuardrailFixture reads a stored paused RunState in format
// version 2 (one status per paused call): its passed input guardrails, with
// Info, must load, re-encode to the same document, and reach the resumed
// Run's report.
func TestRunStateGuardrailFixture(t *testing.T) {
	data, err := os.ReadFile("testdata/runstate-guardrails-golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var state RunState
	if err := json.Unmarshal(data, &state); err != nil {
		t.Fatal(err)
	}
	again, err := json.MarshalIndent(&state, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(append(again, '\n'), data) {
		t.Fatalf("re-encoded state differs:\n%s", again)
	}

	pass := func(name string) *guardrail.Input {
		g, err := guardrail.NewInput(name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
			t.Errorf("input guardrail %q ran again on resume", name)
			return guardrail.Result{}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	del, err := tool.FunctionOf("delete_file", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{}) (string, error) { return "deleted", nil },
		tool.WithNeedsApproval(tool.RequireApproval()))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithID("agent_fixture"), agent.WithModel("m"), agent.WithTools(del), agent.WithInputGuardrails(pass("screen")))
	r, err := New(WithProvider(faketest.New(text("done"))), WithRunInputGuardrails(pass("quiet")))
	if err != nil {
		t.Fatal(err)
	}
	if err := state.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), a, &state)
	if err != nil {
		t.Fatal(err)
	}
	want := []guardrail.Outcome{
		{Guardrail: "screen", AgentID: "agent_fixture", Result: guardrail.Result{Info: map[string]any{"labels": []any{"ok"}, "score": 0.25}}},
		{Guardrail: "quiet", AgentID: "agent_fixture"},
	}
	if res.FinalOutput != "done" || res.Guardrails == nil || !reflect.DeepEqual(res.Guardrails.Input, want) {
		t.Fatalf("resumed: %q %+v", res.FinalOutput, res.Guardrails)
	}
}

// TestRunStateV1IsRejected keeps the end of format version 1 a checked
// contract: a state written in it, with the parallel lists of the paused
// batch, does not load.
func TestRunStateV1IsRejected(t *testing.T) {
	data, err := os.ReadFile("testdata/runstate-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var state RunState
	if err := json.Unmarshal(data, &state); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("err = %v, want ErrInvalidRunState", err)
	}
}
