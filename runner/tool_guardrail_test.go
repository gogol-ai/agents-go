package runner

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

func inGuard(t *testing.T, name string, fn tool.InputGuardrailFunc) *tool.InputGuardrail {
	t.Helper()
	g, err := tool.NewInputGuardrail(name, fn)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func outGuard(t *testing.T, name string, fn tool.OutputGuardrailFunc) *tool.OutputGuardrail {
	t.Helper()
	g, err := tool.NewOutputGuardrail(name, fn)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func rejectCall(id, msg string) *tool.InputGuardrail {
	g, err := tool.NewInputGuardrail("g", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		if in.CallID == id {
			return tool.RejectContent(msg), nil
		}
		return tool.Allow(), nil
	})
	if err != nil {
		panic(err)
	}
	return g
}

func toolResultsOf(list []items.Item) []items.FunctionResult {
	var out []items.FunctionResult
	for _, it := range list {
		if it.Kind == items.ItemToolResult {
			out = append(out, *it.ToolResult)
		}
	}
	return out
}

func TestAgentToolGuardrailDefinitionIsValidated(t *testing.T) {
	target := mustAgent(t, "target", agent.WithModel("m"))
	if _, err := agent.NewAgentTool(target, agent.WithAgentToolInputGuardrails(nil)); !errors.Is(err, agent.ErrInvalidAgentTool) {
		t.Errorf("agent tool nil: %v", err)
	}
}

func TestInputRejectSkipsHandlerAndHooks(t *testing.T) {
	rec := &recorder{}
	var starts []string
	hooks := hooks.Hooks{OnToolStart: func(_ context.Context, in hooks.ToolStartInfo) error { starts = append(starts, in.Call.ID); return nil }}
	fnTool := logTool(t, rec, "t", tool.WithInputGuardrails(rejectCall("c1", "bad arg")))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks))
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil || res.FinalOutput != "ok" {
		t.Fatalf("%v %v", res, err)
	}
	if !slices.Equal(rec.get(), []string{"t:2"}) || !slices.Equal(starts, []string{"c2"}) {
		t.Errorf("ran %v, start hooks %v", rec.get(), starts)
	}
	rs := toolResultsOf(fake.Requests()[1].Items)
	if len(rs) != 2 || rs[0].CallID != "c1" || !rs[0].IsError || rs[0].Output != `{"error":"bad arg"}` || rs[1].CallID != "c2" || rs[1].IsError {
		t.Fatalf("results %+v", rs)
	}
}

func TestInputTripwireStopsWholeBatch(t *testing.T) {
	rec := &recorder{}
	trip := inGuard(t, "no_rm", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		if in.CallID == "c2" {
			return tool.Tripwire("details"), nil
		}
		return tool.Allow(), nil
	})
	fnTool := logTool(t, rec, "t", tool.WithInputGuardrails(trip))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))})
	_, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), ag, items.UserMessage("go"))
	var te *guardrail.TripwireError
	if !errors.Is(err, guardrail.ErrToolInputTripwire) || !errors.Is(err, guardrail.ErrTripwire) || errors.Is(err, guardrail.ErrInputTripwire) ||
		!errors.As(err, &te) || te.Guardrail != "no_rm" || te.Tool != "t" || te.CallID != "c2" || te.Info != "details" {
		t.Fatalf("err = %v", err)
	}
	if len(rec.get()) != 0 {
		t.Errorf("handlers ran: %v", rec.get())
	}
	if strings.Contains(err.Error(), "details") || strings.Contains(err.Error(), `"n"`) {
		t.Errorf("message leaks: %v", err)
	}
}

func TestToolGuardrailFailures(t *testing.T) {
	boom := errors.New("boom")
	for name, fn := range map[string]tool.InputGuardrailFunc{
		"error": func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
			return tool.Allow(), boom
		},
		"panic": func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) { panic("secret-value") },
	} {
		t.Run(name, func(t *testing.T) {
			rec := &recorder{}
			fnTool := logTool(t, rec, "t", tool.WithInputGuardrails(inGuard(t, "g", fn)))
			ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
			fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})
			_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
			var ge *guardrail.Error
			if !errors.Is(err, guardrail.ErrFailed) || errors.Is(err, guardrail.ErrTripwire) || !errors.As(err, &ge) || ge.Kind != guardrail.KindToolInput || ge.CallID != "c1" {
				t.Fatalf("err = %v", err)
			}
			if name == "error" && !errors.Is(err, boom) {
				t.Errorf("cause lost")
			}
			if strings.Contains(err.Error(), "secret-value") || len(rec.get()) != 0 {
				t.Errorf("leak or handler ran: %v %v", err, rec.get())
			}
		})
	}
}

func TestInputGuardrailOrderStopsAtFirstDecision(t *testing.T) {
	var seen []string
	mk := func(name string, d tool.GuardrailDecision) *tool.InputGuardrail {
		return inGuard(t, name, func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
			seen = append(seen, name)
			return d, nil
		})
	}
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithInputGuardrails(mk("a", tool.Allow()), mk("b", tool.RejectContent("")), mk("c", tool.Allow())))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(seen, []string{"a", "b"}) {
		t.Errorf("evaluated %v", seen)
	}
	if rs := toolResultsOf(fake.Requests()[1].Items); rs[0].Output != `{"error":"tool call was not approved"}` && !strings.Contains(rs[0].Output, "error") {
		t.Errorf("generic message missing: %+v", rs)
	}
}

func TestOutputRejectReplacesResultAndEndHookSeesIt(t *testing.T) {
	rec := &recorder{}
	var ended []items.FunctionResult
	hooks := hooks.Hooks{OnToolEnd: func(_ context.Context, in hooks.ToolEndInfo) error { ended = append(ended, in.Result); return nil }}
	guard := outGuard(t, "secrets", func(_ context.Context, in tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		if in.Output != `"done-t"` {
			t.Errorf("output = %q", in.Output)
		}
		return tool.RejectContent("redacted"), nil
	})
	fnTool := logTool(t, rec, "t", tool.WithOutputGuardrails(guard))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake), WithRunHooks(hooks)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	if len(rec.get()) != 1 {
		t.Errorf("handler ran %v", rec.get())
	}
	rs := toolResultsOf(fake.Requests()[1].Items)
	if !rs[0].IsError || rs[0].Output != `{"error":"redacted"}` || len(ended) != 1 || ended[0] != rs[0] {
		t.Errorf("results %+v ended %+v", rs, ended)
	}
}

func TestOutputGuardrailSkippedForHandlerErrors(t *testing.T) {
	called := false
	guard := outGuard(t, "g", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		called = true
		return tool.Allow(), nil
	})
	fnTool, err := tool.FunctionOf("t", "d", []byte(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "", errors.New("fail") }, tool.WithOutputGuardrails(guard))
	if err != nil {
		t.Fatal(err)
	}
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), ag, items.UserMessage("go")); err != nil || called {
		t.Fatalf("err %v called %v", err, called)
	}
}

func TestOutputTripwireIsFatal(t *testing.T) {
	rec := &recorder{}
	guard := outGuard(t, "g", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Tripwire(nil), nil
	})
	fnTool := logTool(t, rec, "t", tool.WithOutputGuardrails(guard))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})
	_, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), ag, items.UserMessage("go"))
	if !errors.Is(err, guardrail.ErrToolOutputTripwire) {
		t.Fatalf("err = %v", err)
	}
}

func TestGuardrailsAfterApprovalAndOnlyForApprovedCalls(t *testing.T) {
	rec := &recorder{}
	var checked []string
	guard := inGuard(t, "g", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		checked = append(checked, in.CallID)
		return tool.Allow(), nil
	})
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()), tool.WithInputGuardrails(guard))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)
	if len(checked) != 0 {
		t.Fatalf("guardrails ran before approval: %v", checked)
	}
	_ = ie.State.Approve("c1")
	_ = ie.State.Reject("c2", "no")
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(checked, []string{"c1"}) || !slices.Equal(rec.get(), []string{"t:1"}) {
		t.Errorf("checked %v ran %v", checked, rec.get())
	}
}

func TestGuardrailsOnConcurrentBatch(t *testing.T) {
	rec := &recorder{}
	in := rejectCall("c2", "no")
	out := outGuard(t, "o", func(_ context.Context, x tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		if x.CallID == "c3" {
			return tool.RejectContent("hidden"), nil
		}
		return tool.Allow(), nil
	})
	fnTool := logTool(t, rec, "t", tool.WithInputGuardrails(in), tool.WithOutputGuardrails(out))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`), fc("c3", "t", `{"n":3}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake), WithToolConcurrency(3)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	rs := toolResultsOf(fake.Requests()[1].Items)
	if len(rs) != 3 || rs[0].IsError || !rs[1].IsError || rs[1].Output != `{"error":"no"}` || rs[2].Output != `{"error":"hidden"}` {
		t.Fatalf("results %+v", rs)
	}
	got := rec.get()
	slices.Sort(got)
	if !slices.Equal(got, []string{"t:1", "t:3"}) {
		t.Errorf("ran %v", got)
	}
	assertNoLeftoverGoroutines(t)
}

func TestRejectedResultDoesNotEndRunWithStopOnFirstTool(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithInputGuardrails(rejectCall("c1", "no")))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil || res.FinalOutput != "done-t" {
		t.Fatalf("%v %v", res, err)
	}
}

func TestAgentToolOutputGuardrailSeesExtractedText(t *testing.T) {
	worker := mustAgent(t, "worker", agent.WithModel("m-worker"))
	var seen string
	guard := outGuard(t, "g", func(_ context.Context, in tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		seen = in.Output
		return tool.Allow(), nil
	})
	at, err := agent.NewAgentTool(worker, agent.WithAgentToolOutputGuardrails(guard),
		agent.WithAgentToolOutputExtractor(func(context.Context, agent.AgentToolOutputInput) (string, error) { return "extracted", nil }))
	if err != nil {
		t.Fatal(err)
	}
	boss := mustAgent(t, "boss", agent.WithModel("m-boss"), agent.WithAgentTools(at))
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		switch {
		case req.Model == "m-worker":
			return faketest.TextResponse("raw"), nil
		case len(req.Items) == 1:
			return callsResp(fc("c1", at.Name(), `{"input":"hi"}`)), nil
		}
		return faketest.TextResponse("done"), nil
	})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), boss, items.UserMessage("go")); err != nil || seen != "extracted" {
		t.Fatalf("err %v seen %q", err, seen)
	}
}
