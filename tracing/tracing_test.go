package tracing_test

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
	"github.com/gogol-ai/agents-go/tracing"
)

// scripted replies per model name, in order.
type scripted struct {
	mu    sync.Mutex
	steps map[string][]model.Response
}

func (p *scripted) Generate(_ context.Context, req model.Request) (model.Response, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	q := p.steps[req.Model]
	if len(q) == 0 {
		return model.Response{}, errors.New("exhausted")
	}
	p.steps[req.Model] = q[1:]
	return q[0], nil
}

func text(s string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &s}},
		Usage: &model.Usage{InputTokens: 3, OutputTokens: 2}}
}

func call(id, name, args string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}}}}
}

func find(spans []*tracing.RecordedSpan, kind tracing.SpanKind, name string) *tracing.RecordedSpan {
	for _, s := range spans {
		if s.Kind == kind && s.Name == name {
			return s
		}
	}
	return nil
}

func TestTraceTree(t *testing.T) {
	echo, err := tool.FunctionOf("echo", "echo", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "secret", nil })
	if err != nil {
		t.Fatal(err)
	}
	inner, _ := agent.New("inner", agent.WithModel("m-inner"), agent.WithTools(echo))
	innerTool, err := agent.NewAgentTool(inner, agent.WithAgentToolName("ask_inner"))
	if err != nil {
		t.Fatal(err)
	}
	other, _ := agent.New("other", agent.WithModel("m-other"))
	root, err := agent.New("root", agent.WithModel("m-root"),
		agent.WithAgentTools(innerTool), agent.WithHandoffs(agent.HandoffTo(other)))
	if err != nil {
		t.Fatal(err)
	}
	p := &scripted{steps: map[string][]model.Response{
		"m-root":  {call("c1", "ask_inner", `{"input":"hi"}`), call("c2", "transfer_to_other", `{}`)},
		"m-inner": {call("c3", "echo", `{}`), text("inner done")},
		"m-other": {text("final")},
	}}
	r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		t.Fatal(err)
	}

	for _, sensitive := range []bool{false, true} {
		p.steps = map[string][]model.Response{
			"m-root":  {call("c1", "ask_inner", `{"input":"hi"}`), call("c2", "transfer_to_other", `{}`)},
			"m-inner": {call("c3", "echo", `{}`), text("inner done")},
			"m-other": {text("final")},
		}
		rec := tracing.NewRecorder()
		ctx, tr := tracing.Start(context.Background(), rec, "wf",
			tracing.WithSensitiveData(sensitive), tracing.WithAttributes(tracing.Attr("group", "g1")))
		if _, err := r.Run(ctx, root, items.UserMessage("go")); err != nil {
			t.Fatal(err)
		}
		tr.End(nil)
		tr.End(nil) // idempotent

		spans := rec.Spans()
		for _, s := range spans {
			if !s.Ended {
				t.Errorf("span %s/%s not ended", s.Kind, s.Name)
			}
		}
		wf := find(spans, tracing.KindTrace, "wf")
		rootAgent := find(spans, tracing.KindAgent, "root")
		askInner := find(spans, tracing.KindTool, "ask_inner")
		innerAgent := find(spans, tracing.KindAgent, "inner")
		echoSpan := find(spans, tracing.KindTool, "echo")
		hand := find(spans, tracing.KindHandoff, "handoff root -> other")
		otherAgent := find(spans, tracing.KindAgent, "other")
		for name, s := range map[string]*tracing.RecordedSpan{"wf": wf, "root": rootAgent, "ask": askInner,
			"inner": innerAgent, "echo": echoSpan, "handoff": hand, "other": otherAgent} {
			if s == nil {
				t.Fatalf("missing span %s in %d spans", name, len(spans))
			}
		}
		if wf.Attributes["group"] != "g1" || wf.Parent != nil {
			t.Errorf("root span: %+v", wf)
		}
		if rootAgent.Parent != wf || askInner.Parent != rootAgent || innerAgent.Parent != askInner ||
			echoSpan.Parent != innerAgent || hand.Parent != wf || otherAgent.Parent != wf {
			t.Errorf("wrong parenting")
		}
		_, hasArgs := echoSpan.Attributes["tool.output"]
		if hasArgs != sensitive {
			t.Errorf("sensitive=%v but tool.output present=%v", sensitive, hasArgs)
		}
		var llm *tracing.RecordedSpan
		for _, s := range spans {
			if s.Kind == tracing.KindLLM && s.Name == "llm m-other" {
				llm = s
			}
		}
		if llm == nil || llm.Parent != otherAgent || llm.Attributes["usage.input_tokens"] != int64(3) {
			t.Errorf("llm span: %+v", llm)
		}
	}
}

func TestFailedRunClosesSpans(t *testing.T) {
	a, _ := agent.New("a", agent.WithModel("m"))
	p := &scripted{steps: map[string][]model.Response{}}
	r, _ := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	_, err := r.Run(ctx, a, items.UserMessage("x"))
	if err == nil {
		t.Fatal("want error")
	}
	tr.End(err)
	for _, s := range rec.Spans() {
		if !s.Ended || s.Err == nil {
			t.Errorf("span %s: ended=%v err=%v", s.Name, s.Ended, s.Err)
		}
	}
}

func TestNoTraceInContext(t *testing.T) {
	a, _ := agent.New("a", agent.WithModel("m"))
	p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
	r, _ := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
		t.Fatal(err)
	}
	_, tr := tracing.Start(context.Background(), nil, "x")
	tr.End(nil)
}

func TestFailedNestedRunWithReusedCallID(t *testing.T) {
	echo, err := tool.FunctionOf("echo", "echo", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "x", nil })
	if err != nil {
		t.Fatal(err)
	}
	inner, _ := agent.New("inner", agent.WithModel("m-inner"), agent.WithTools(echo))
	innerTool, err := agent.NewAgentTool(inner, agent.WithAgentToolName("ask_inner"))
	if err != nil {
		t.Fatal(err)
	}
	root, _ := agent.New("root", agent.WithModel("m-root"), agent.WithAgentTools(innerTool))
	// The nested Agent reuses the call ID of the AgentTool call that created
	// it, then its provider fails, which becomes an error result.
	p := &scripted{steps: map[string][]model.Response{
		"m-root":  {call("c1", "ask_inner", `{"input":"hi"}`), text("done")},
		"m-inner": {call("c1", "echo", `{}`)},
	}}
	r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()),
		runner.WithToolErrorPolicy(runner.ToolErrorPolicy{Execution: runner.ReturnErrorToModel}))
	if err != nil {
		t.Fatal(err)
	}
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	if _, err := r.Run(ctx, root, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	spans := rec.Spans()
	for _, s := range spans {
		if s.Kind != tracing.KindTrace && !s.Ended {
			t.Errorf("span %s is still open after the Run", s.Name)
		}
	}
	tr.End(nil)
	fnTool := find(spans, tracing.KindTool, "ask_inner")
	ag := find(spans, tracing.KindAgent, "inner")
	e := find(spans, tracing.KindTool, "echo")
	if fnTool == nil || ag == nil || e == nil {
		t.Fatalf("missing spans")
	}
	if ag.Parent != fnTool || e.Parent != ag {
		t.Fatalf("wrong parents: inner under %v, echo under %v", ag.Parent, e.Parent)
	}
	if fnTool.Err == nil || ag.Err == nil || e.Err != nil {
		t.Fatalf("errors: tool %v, inner %v, echo %v", fnTool.Err, ag.Err, e.Err)
	}
	if ag.EndTime.Before(e.EndTime) || fnTool.EndTime.Before(ag.EndTime) {
		t.Fatalf("end order: echo %v, inner %v, tool %v", e.EndTime, ag.EndTime, fnTool.EndTime)
	}
}
