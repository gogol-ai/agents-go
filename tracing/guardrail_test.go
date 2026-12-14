package tracing_test

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
	"github.com/gogol-ai/agents-go/tracing"
)

func inputGuard(t *testing.T, name string, trip bool, wait time.Duration, opts ...guardrail.InputOption) *guardrail.Input {
	t.Helper()
	g, err := guardrail.NewInput(name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		time.Sleep(wait)
		return guardrail.Result{TripwireTriggered: trip}, nil
	}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func traced(t *testing.T, tracer tracing.Tracer, ag *agent.Agent, p model.Provider, opts ...runner.Option) error {
	t.Helper()
	r, err := runner.New(append([]runner.Option{runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks())}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	ctx, tr := tracing.Start(context.Background(), tracer, "wf")
	_, err = r.Run(ctx, ag, items.UserMessage("hi"))
	tr.End(err)
	return err
}

func TestRecorderExplicitTimes(t *testing.T) {
	rec := tracing.NewRecorder()
	start := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	s := rec.StartSpan(context.Background(), nil, tracing.SpanInfo{Kind: tracing.KindGuardrail, Name: "g", Start: start})
	s.(tracing.TimedSpan).EndAt(nil, start.Add(time.Second))
	got := rec.Spans()[0]
	if !got.StartTime.Equal(start) || !got.EndTime.Equal(start.Add(time.Second)) || !got.Ended {
		t.Fatalf("span = %+v", got)
	}
}

func TestGuardrailSpanTripped(t *testing.T) {
	rec := tracing.NewRecorder()
	a, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(inputGuard(t, "blocker", true, 0)))
	err := traced(t, rec, a, &scripted{steps: map[string][]model.Response{"m": {text("x")}}})
	var te *guardrail.TripwireError
	if !errors.As(err, &te) {
		t.Fatalf("err = %v", err)
	}
	spans := rec.Spans()
	g := find(spans, tracing.KindGuardrail, "blocker")
	if g == nil || g.Attributes[tracing.AttrGuardrailTriggered] != true || g.Err != nil || !g.Ended {
		t.Fatalf("guardrail span = %+v", g)
	}
	// A blocking input guardrail of the root execution hangs under the root.
	if g.Parent != spans[0] || g.Attributes[tracing.AttrGuardrailKind] != "input" {
		t.Fatalf("parent = %+v", g.Parent)
	}
	for _, s := range spans {
		if !s.Ended {
			t.Fatalf("span %s left open", s.Name)
		}
	}
}

func TestGuardrailSpanParallelTiming(t *testing.T) {
	rec := tracing.NewRecorder()
	a, _ := agent.New("a", agent.WithModel("m"),
		agent.WithInputGuardrails(inputGuard(t, "par", false, 30*time.Millisecond, guardrail.WithParallel())))
	if err := traced(t, rec, a, &scripted{steps: map[string][]model.Response{"m": {text("x")}}}); err != nil {
		t.Fatal(err)
	}
	spans := rec.Spans()
	g, llm, ag := find(spans, tracing.KindGuardrail, "par"), find(spans, tracing.KindLLM, "llm m"), find(spans, tracing.KindAgent, "a")
	if g == nil || g.Parent != ag || g.Attributes[tracing.AttrGuardrailParallel] != true {
		t.Fatalf("guardrail span = %+v", g)
	}
	if g.StartTime.After(llm.EndTime) || g.EndTime.Sub(g.StartTime) < 30*time.Millisecond {
		t.Fatalf("timing: guardrail %v..%v, llm ends %v", g.StartTime, g.EndTime, llm.EndTime)
	}
}

func TestGuardrailSpanTools(t *testing.T) {
	deny, _ := tool.NewInputGuardrail("deny", func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.RejectContent("no"), nil
	})
	boom := errors.New("boom")
	check, _ := tool.NewOutputGuardrail("check", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	search, _ := tool.FunctionOf("search", "s", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "r", nil }, tool.WithInputGuardrails(deny))
	echo, _ := tool.FunctionOf("echo", "e", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "r", nil }, tool.WithOutputGuardrails(check))
	a, _ := agent.New("a", agent.WithModel("m"), agent.WithTools(search, echo))
	rec := tracing.NewRecorder()
	p := &scripted{steps: map[string][]model.Response{"m": {
		{Output: append(call("c1", "search", `{}`).Output, call("c2", "echo", `{}`).Output...)}, text("done")}}}
	if err := traced(t, rec, a, p); err != nil {
		t.Fatal(err)
	}
	spans := rec.Spans()
	d, c := find(spans, tracing.KindGuardrail, "deny"), find(spans, tracing.KindGuardrail, "check")
	if d == nil || d.Attributes[tracing.AttrToolCallID] != "c1" || d.Attributes[tracing.AttrToolName] != "search" ||
		d.Attributes[tracing.AttrGuardrailRejected] != true || d.Parent != find(spans, tracing.KindAgent, "a") {
		t.Fatalf("deny span = %+v", d)
	}
	if c == nil || c.Parent != find(spans, tracing.KindTool, "echo") {
		t.Fatalf("check span parent = %+v", c)
	}

	// A failing guardrail ends its span with the error.
	bad, _ := tool.NewOutputGuardrail("bad", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.GuardrailDecision{}, boom
	})
	fnTool, _ := tool.FunctionOf("t", "t", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "r", nil }, tool.WithOutputGuardrails(bad))
	a, _ = agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	rec = tracing.NewRecorder()
	_ = traced(t, rec, a, &scripted{steps: map[string][]model.Response{"m": {call("c1", "t", `{}`)}}})
	if g := find(rec.Spans(), tracing.KindGuardrail, "bad"); g == nil || !errors.Is(g.Err, boom) {
		t.Fatalf("bad span = %+v", g)
	}
}

// untimed is a Tracer whose spans only support End.
type untimed struct{ ended, started int }

type untimedSpan struct{ t *untimed }

func (u *untimed) StartSpan(context.Context, tracing.Span, tracing.SpanInfo) tracing.Span {
	u.started++
	return untimedSpan{u}
}
func (s untimedSpan) SetAttributes(...tracing.Attribute) {}
func (s untimedSpan) End(error)                          { s.t.ended++ }

func TestGuardrailSpanWithoutTimedSpans(t *testing.T) {
	u := &untimed{}
	a, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(inputGuard(t, "g", false, 0)))
	if err := traced(t, u, a, &scripted{steps: map[string][]model.Response{"m": {text("x")}}}); err != nil {
		t.Fatal(err)
	}
	// root, guardrail, agent, llm
	if u.started != 4 || u.ended != 4 {
		t.Fatalf("started %d, ended %d", u.started, u.ended)
	}
}
