package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// Benchmarks of the paths that read Agent configuration through the Engine
// contract on every turn: request preparation and a tool batch.

type benchIn struct {
	N int `json:"n"`
}

// benchAgent has ten function tools, three AgentTools, three handoffs,
// settings with Extra, and an input and an output guardrail.
func benchAgent(b *testing.B) *agent.Agent {
	b.Helper()
	var ts []*tool.Function
	for i := range 10 {
		ft, err := tool.FunctionOf(fmt.Sprintf("tool_%d", i), "A tool.",
			json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}`),
			func(_ context.Context, in benchIn) (int, error) { return in.N, nil })
		if err != nil {
			b.Fatal(err)
		}
		ts = append(ts, ft)
	}
	var ats []*agent.AgentTool
	var hs []*agent.Handoff
	for i := range 3 {
		target, err := agent.New(fmt.Sprintf("helper_%d", i), agent.WithModel("m"))
		if err != nil {
			b.Fatal(err)
		}
		at, err := agent.NewAgentTool(target)
		if err != nil {
			b.Fatal(err)
		}
		ats = append(ats, at)
		dest, err := agent.New(fmt.Sprintf("dest_%d", i), agent.WithModel("m"))
		if err != nil {
			b.Fatal(err)
		}
		hs = append(hs, agent.HandoffTo(dest))
	}
	in, err := guardrail.NewInput("in", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil })
	if err != nil {
		b.Fatal(err)
	}
	out, err := guardrail.OutputOf("out", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	if err != nil {
		b.Fatal(err)
	}
	a, err := agent.New("bench", agent.WithModel("m"), agent.WithTools(ts...), agent.WithAgentTools(ats...), agent.WithHandoffs(hs...),
		agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.2), Extra: map[string]json.RawMessage{"k": json.RawMessage(`1`)}}),
		agent.WithInputGuardrails(in), agent.WithOutputGuardrails(out))
	if err != nil {
		b.Fatal(err)
	}
	return a
}

func BenchmarkModelRequest(b *testing.B) {
	s := newRunState(benchAgent(b), "hi")
	b.ReportAllocs()
	for b.Loop() {
		_ = s.modelRequest("instructions")
	}
}

// BenchmarkRunToolBatch runs a Run whose first turn calls five function
// tools and whose second answers.
func BenchmarkRunToolBatch(b *testing.B) {
	a := benchAgent(b)
	var cs []items.FunctionCall
	for i := range 5 {
		cs = append(cs, items.FunctionCall{ID: fmt.Sprintf("c%d", i), Name: fmt.Sprintf("tool_%d", i), Arguments: json.RawMessage(`{"n":1}`)})
	}
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(cs...)}, faketest.Response{Response: faketest.TextResponse("done")})
		r, err := New(WithProvider(fake))
		if err != nil {
			b.Fatal(err)
		}
		if _, err := r.Run(ctx, a, items.UserMessage("go")); err != nil {
			b.Fatal(err)
		}
	}
}
