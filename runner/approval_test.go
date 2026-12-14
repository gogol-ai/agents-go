package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

func fc(id, name, args string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}
}

func callsResp(calls ...items.FunctionCall) model.Response {
	var outs []model.Output
	for _, c := range calls {
		outs = append(outs, faketest.CallOutput("", c))
	}
	return faketest.ResponseOf(outs...)
}

// recorder logs the order handlers ran in.
type recorder struct {
	mu  sync.Mutex
	log []string
}

func (r *recorder) add(s string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.log = append(r.log, s)
}

func (r *recorder) get() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.log)
}

// logTool is a function tool whose handler logs "<name>:<n>" for its
// argument n.
func logTool(t *testing.T, rec *recorder, name string, opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"}}}`),
		func(_ context.Context, in struct {
			N int `json:"n"`
		}) (string, error) {
			rec.add(name + ":" + string(rune('0'+in.N)))
			return "done-" + name, nil
		}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func needsApprovalWhen(fn func(tool.ApprovalInput) bool) tool.ApprovalPolicy {
	return func(_ context.Context, in tool.ApprovalInput) (bool, error) { return fn(in), nil }
}

// pausedRun runs agent until it pauses and returns the interruption.
func pausedRun(t *testing.T, r *Runner, ag *agent.Agent) *InterruptedError {
	t.Helper()
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	var ie *InterruptedError
	if res != nil || !errors.As(err, &ie) {
		t.Fatalf("Run = %v, %v; want an interruption", res, err)
	}
	if !errors.Is(err, ErrInterrupted) {
		t.Fatalf("interruption does not match ErrInterrupted: %v", err)
	}
	return ie
}

func TestApprovalOptionsAreValidated(t *testing.T) {
	schema := json.RawMessage(`{"type":"object"}`)
	h := func(context.Context, map[string]any) (string, error) { return "", nil }
	if _, err := tool.FunctionOf("t", "d", schema, h, tool.WithNeedsApproval(nil)); !errors.Is(err, tool.ErrInvalidTool) {
		t.Errorf("nil policy: %v", err)
	}
	if _, err := tool.FunctionOf("t", "d", schema, h, tool.WithNeedsApproval(tool.RequireApproval()), tool.WithNeedsApproval(tool.RequireApproval())); !errors.Is(err, tool.ErrInvalidTool) {
		t.Errorf("twice: %v", err)
	}
	target := mustAgent(t, "target", agent.WithModel("m"))
	if _, err := agent.NewAgentTool(target, agent.WithAgentToolNeedsApproval(nil)); !errors.Is(err, agent.ErrInvalidAgentTool) {
		t.Errorf("agent tool nil policy: %v", err)
	}
	if _, err := agent.NewAgentTool(target, agent.WithAgentToolNeedsApproval(tool.RequireApproval()), agent.WithAgentToolNeedsApproval(tool.RequireApproval())); !errors.Is(err, agent.ErrInvalidAgentTool) {
		t.Errorf("agent tool twice: %v", err)
	}
}

func TestMixedBatchPausesBeforeAnyCall(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	safe := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky, safe))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "safe", `{"n":2}`))})
	r := mustRunner(t, WithProvider(fake))

	ie := pausedRun(t, r, ag)
	if got := rec.get(); len(got) != 0 {
		t.Fatalf("handlers ran before approval: %v", got)
	}
	if len(ie.Pending) != 1 || ie.Pending[0].CallID != "c1" || ie.Pending[0].Tool != "risky" ||
		ie.Pending[0].ToolType != tool.TypeFunction || string(ie.Pending[0].Arguments) != `{"n":1}` {
		t.Fatalf("pending = %+v", ie.Pending)
	}
	if fake.Calls() != 1 {
		t.Errorf("model calls = %d, want 1", fake.Calls())
	}
	if !strings.Contains(ie.Error(), "1 tool call") || strings.Contains(ie.Error(), `"n"`) {
		t.Errorf("error text %q", ie.Error())
	}
}

func TestPendingRequestsAreCopies(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)

	ie.Pending[0].Arguments[5] = '9' // {"n":1} -> {"n":9}
	p := ie.State.Pending()
	p[0].Arguments[5] = '8'
	if got := string(ie.State.Pending()[0].Arguments); got != `{"n":1}` {
		t.Fatalf("state arguments changed: %s", got)
	}
	if err := ie.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if got := rec.get(); len(got) != 1 || got[0] != "risky:1" {
		t.Fatalf("ran %v, want the original arguments", got)
	}
}

func TestApproveAndResumeRunsBatchInOrder(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	safe := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky, safe))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "safe", `{"n":1}`), fc("c2", "risky", `{"n":2}`), fc("c3", "safe", `{"n":3}`))},
		faketest.Response{Response: faketest.TextResponse("final")})
	r := mustRunner(t, WithProvider(fake))

	ie := pausedRun(t, r, ag)
	if err := ie.State.Approve("c2"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"safe:1", "risky:2", "safe:3"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v, want %v", rec.get(), want)
	}
	if res.FinalOutput != "final" || res.Turns != 2 || res.RootTurns != 2 {
		t.Errorf("result = %q turns %d/%d", res.FinalOutput, res.Turns, res.RootTurns)
	}
	// The second request carries the whole batch, calls then results.
	list := fake.Requests()[1].Items
	var kinds []items.Kind
	for _, it := range list {
		kinds = append(kinds, it.Kind)
	}
	want := []items.Kind{items.ItemUser, items.ItemToolCall, items.ItemToolCall, items.ItemToolCall, items.ItemToolResult, items.ItemToolResult, items.ItemToolResult}
	if !slices.Equal(kinds, want) {
		t.Errorf("history kinds %v, want %v", kinds, want)
	}
	if len(res.History()) != 8 {
		t.Errorf("result history has %d items, want 8", len(res.History()))
	}
}

func TestRejectedCallsGetErrorResults(t *testing.T) {
	rec := &recorder{}
	var starts, ends []string
	hooks := hooks.Hooks{
		OnToolStart: func(_ context.Context, in hooks.ToolStartInfo) error { starts = append(starts, in.Call.ID); return nil },
		OnToolEnd:   func(_ context.Context, in hooks.ToolEndInfo) error { ends = append(ends, in.Call.ID); return nil },
	}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	safe := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky, safe))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "safe", `{"n":2}`), fc("c3", "risky", `{"n":3}`))},
		faketest.Response{Response: faketest.TextResponse("final")})
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks))

	ie := pausedRun(t, r, ag)
	if err := ie.State.Reject("c1", "not today"); err != nil {
		t.Fatal(err)
	}
	if err := ie.State.Reject("c3", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if want := []string{"safe:2"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v, want %v", rec.get(), want)
	}
	if !slices.Equal(starts, []string{"c2"}) || !slices.Equal(ends, []string{"c2"}) {
		t.Errorf("tool hooks: starts %v ends %v, want only c2", starts, ends)
	}
	var results []items.FunctionResult
	for _, it := range fake.Requests()[1].Items {
		if it.Kind == items.ItemToolResult {
			results = append(results, *it.ToolResult)
		}
	}
	if len(results) != 3 || results[0].CallID != "c1" || results[1].CallID != "c2" || results[2].CallID != "c3" {
		t.Fatalf("results %+v, want c1 c2 c3 in call order", results)
	}
	if !results[0].IsError || results[0].Output != `{"error":"not today"}` {
		t.Errorf("c1 = %+v", results[0])
	}
	if results[1].IsError || results[1].Output != `"done-safe"` {
		t.Errorf("c2 = %+v", results[1])
	}
	if !results[2].IsError || results[2].Output != `{"error":"tool call was not approved"}` {
		t.Errorf("c3 = %+v", results[2])
	}
}

func TestRejectedCallsDoNotEndRunWithToolUseBehavior(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	safe := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky, safe), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "safe", `{"n":2}`))})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)
	if err := ie.State.Reject("c1", ""); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done-safe" || fake.Calls() != 1 {
		t.Errorf("final %q after %d model calls, want the second call's result and no model call", res.FinalOutput, fake.Calls())
	}
}

func TestUndecidedAndUnknownDecisions(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	safe := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky, safe))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "safe", `{"n":2}`))})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)

	if _, err := r.Resume(context.Background(), ag, ie.State); !errors.Is(err, ErrUndecidedApproval) {
		t.Fatalf("undecided: %v", err)
	}
	if fake.Calls() != 1 || len(rec.get()) != 0 {
		t.Fatal("an undecided resume did work")
	}
	for _, id := range []string{"nope", "c2"} { // c2 needs no approval
		if err := ie.State.Approve(id); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("Approve(%q) = %v, want ErrInvalidRunState", id, err)
		}
	}
	if len(ie.State.Pending()) != 1 {
		t.Errorf("pending = %v", ie.State.Pending())
	}
	// A failed resume does not consume the state.
	if err := ie.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	if len(ie.State.Pending()) != 0 {
		t.Errorf("pending after approval = %v", ie.State.Pending())
	}
}

func TestPolicyIsEvaluatedOncePerCallAndPerCall(t *testing.T) {
	rec := &recorder{}
	var seen []tool.ApprovalInput
	policy := func(_ context.Context, in tool.ApprovalInput) (bool, error) {
		seen = append(seen, in)
		return in.Arguments != nil && strings.Contains(string(in.Arguments), `"n":1`), nil
	}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(policy))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)
	if len(seen) != 2 || seen[0].CallID != "c1" || seen[1].CallID != "c2" || seen[0].Agent != ag.Info() || seen[0].Depth != 0 ||
		seen[0].ToolType != tool.TypeFunction || seen[0].Tool != "t" {
		t.Fatalf("policy inputs %+v", seen)
	}
	if len(ie.Pending) != 1 || ie.Pending[0].CallID != "c1" {
		t.Fatalf("pending %+v, want only c1", ie.Pending)
	}
	_ = ie.State.Approve("c1")
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 {
		t.Errorf("policy ran again on resume: %d evaluations", len(seen))
	}
}

func TestPolicyFailuresFailTheRunBeforeAnyCall(t *testing.T) {
	boom := errors.New("policy boom")
	for name, policy := range map[string]tool.ApprovalPolicy{
		"error": func(context.Context, tool.ApprovalInput) (bool, error) { return false, boom },
		"panic": func(context.Context, tool.ApprovalInput) (bool, error) { panic("secret-panic-value") },
	} {
		t.Run(name, func(t *testing.T) {
			rec := &recorder{}
			fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(policy))
			plain := logTool(t, rec, "plain")
			ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(plain, fnTool))
			fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "plain", `{"n":1}`), fc("c2", "t", `{"n":2}`))})
			r := mustRunner(t, WithProvider(fake))
			_, err := r.Run(context.Background(), ag, items.UserMessage("go"))
			var ce *tool.ApprovalCheckError
			if !errors.Is(err, tool.ErrApprovalCheckFailed) || !errors.As(err, &ce) || ce.CallID != "c2" || ce.Tool != "t" {
				t.Fatalf("err = %v", err)
			}
			if name == "error" && !errors.Is(err, boom) {
				t.Errorf("cause lost: %v", err)
			}
			if strings.Contains(err.Error(), "secret-panic-value") {
				t.Errorf("panic value leaked: %v", err)
			}
			if len(rec.get()) != 0 {
				t.Errorf("handlers ran: %v", rec.get())
			}
		})
	}
}

func TestInvalidBatchEvaluatesNoPolicy(t *testing.T) {
	rec := &recorder{}
	evaluated := false
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(func(context.Context, tool.ApprovalInput) (bool, error) {
		evaluated = true
		return true, nil
	}))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "missing", `{}`))})
	r := mustRunner(t, WithProvider(fake))
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if !errors.Is(err, ErrToolNotFound) || evaluated {
		t.Fatalf("err = %v, policy evaluated = %v", err, evaluated)
	}
}

func TestNoPolicyNeverInterrupts(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil || res.FinalOutput != "ok" {
		t.Fatalf("%v %v", res, err)
	}
}

func TestBudgetsAcrossAPause(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(needsApprovalWhen(func(in tool.ApprovalInput) bool { return in.CallID == "c1" })))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	script := func() *faketest.Provider {
		return faketest.New(
			faketest.Response{Response: faketest.WithUsage(callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`)), 10, 1)},
			faketest.Response{Response: faketest.WithUsage(callsResp(fc("c3", "t", `{"n":3}`)), 20, 2)},
			faketest.Response{Response: callsResp(fc("c4", "t", `{"n":4}`))})
	}

	// Limit 3: the paused batch counts 2 once, the next batch of 1 fits,
	// and the one after does not.
	r := mustRunner(t, WithProvider(script()), WithMaxToolCalls(3))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	_, err := r.Resume(context.Background(), ag, ie.State)
	if !errors.Is(err, ErrToolCallBudgetExceeded) {
		t.Fatalf("err = %v, want the budget exceeded by the fourth call", err)
	}
	if want := []string{"t:1", "t:2", "t:3"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v, want %v", rec.get(), want)
	}

	// Turns and usage continue.
	rec.log = nil
	r2 := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: faketest.WithUsage(callsResp(fc("c1", "t", `{"n":1}`)), 10, 1)},
		faketest.Response{Response: faketest.WithUsage(faketest.TextResponse("done"), 20, 2)})))
	ie = pausedRun(t, r2, ag)
	_ = ie.State.Approve("c1")
	res, err := r2.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if res.Turns != 2 || res.Usage.InputTokens != 30 || res.Usage.OutputTokens != 3 {
		t.Errorf("turns %d usage %+v, want 2 turns and the summed usage", res.Turns, res.Usage)
	}
}

func TestLimitsComeFromTheResumingRunner(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	first := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})))
	ie := pausedRun(t, first, ag)
	_ = ie.State.Approve("c1")

	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("never")})
	strict := mustRunner(t, WithProvider(fake), WithMaxTurns(1))
	_, err := strict.Resume(context.Background(), ag, ie.State)
	if !errors.Is(err, ErrMaxTurnsExceeded) || fake.Calls() != 0 {
		t.Fatalf("err = %v after %d model calls, want the turn limit before the next call", err, fake.Calls())
	}
}

func TestStateIsSingleUse(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("second resume: %v", err)
	}
	if _, err := ie.State.MarshalJSON(); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("marshal of a consumed state: %v", err)
	}
	if err := ie.State.Approve("c1"); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("decide on a consumed state: %v", err)
	}
	if len(rec.get()) != 1 {
		t.Errorf("ran %v", rec.get())
	}
	var nilState *RunState
	if _, err := r.Resume(context.Background(), ag, nilState); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("nil state: %v", err)
	}
}

func TestResumedRunPausesAgain(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: callsResp(fc("c2", "t", `{"n":2}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	_, err := r.Resume(context.Background(), ag, ie.State)
	var ie2 *InterruptedError
	if !errors.As(err, &ie2) || ie2.State == ie.State || len(ie2.Pending) != 1 || ie2.Pending[0].CallID != "c2" {
		t.Fatalf("second pause: %v", err)
	}
	_ = ie2.State.Approve("c2")
	res, err := r.Resume(context.Background(), ag, ie2.State)
	if err != nil || res.FinalOutput != "ok" || res.Turns != 3 {
		t.Fatalf("%v %v", res, err)
	}
	if want := []string{"t:1", "t:2"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v", rec.get())
	}
}

func TestConcurrentBatchAfterResumeRunsApprovedCalls(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(needsApprovalWhen(func(in tool.ApprovalInput) bool { return in.CallID != "c3" })))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`), fc("c3", "t", `{"n":3}`), fc("c4", "t", `{"n":4}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(3))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	_ = ie.State.Reject("c2", "no")
	_ = ie.State.Approve("c4")
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	got := rec.get()
	slices.Sort(got)
	if want := []string{"t:1", "t:3", "t:4"}; !slices.Equal(got, want) {
		t.Errorf("ran %v, want %v", got, want)
	}
	var ids []string
	for _, it := range fake.Requests()[1].Items {
		if it.Kind == items.ItemToolResult {
			ids = append(ids, it.ToolResult.CallID)
		}
	}
	if !slices.Equal(ids, []string{"c1", "c2", "c3", "c4"}) {
		t.Errorf("results in order %v", ids)
	}
	assertNoLeftoverGoroutines(t)
}

func TestNestedApprovalsAreRejectedBeforeAnyCall(t *testing.T) {
	rec := &recorder{}
	inner := logTool(t, rec, "inner_tool", tool.WithNeedsApproval(tool.RequireApproval()))
	worker := mustAgent(t, "worker", agent.WithModel("m"), agent.WithTools(inner))
	at := mustAgentTool(t, worker)
	boss := mustAgent(t, "boss", agent.WithModel("m"), agent.WithAgentTools(at))
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("never")})
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), boss, items.UserMessage("go"))
	if !errors.Is(err, ErrUnsupportedApproval) || fake.Calls() != 0 {
		t.Fatalf("err = %v after %d model calls", err, fake.Calls())
	}

	// A handoff target of a nested agent counts as nested too.
	deep := mustAgent(t, "deep", agent.WithModel("m"), agent.WithTools(inner))
	mid := mustAgent(t, "mid", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(deep)))
	boss2 := mustAgent(t, "boss2", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, mid)))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), boss2, items.UserMessage("go")); !errors.Is(err, ErrUnsupportedApproval) {
		t.Fatalf("handoff target: %v", err)
	}
}

func TestPolicyOnTheAgentToolCallItselfPauses(t *testing.T) {
	worker := mustAgent(t, "worker", agent.WithModel("m-worker"))
	at, err := agent.NewAgentTool(worker, agent.WithAgentToolNeedsApproval(tool.RequireApproval()))
	if err != nil {
		t.Fatal(err)
	}
	boss := mustAgent(t, "boss", agent.WithModel("m-boss"), agent.WithAgentTools(at))
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		switch {
		case req.Model == "m-worker":
			return faketest.TextResponse("worker says hi"), nil
		case len(req.Items) == 1:
			return callsResp(fc("c1", at.Name(), `{"input":"hello"}`)), nil
		default:
			return faketest.TextResponse("boss done"), nil
		}
	})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, boss)
	if len(ie.Pending) != 1 || ie.Pending[0].ToolType != tool.TypeAgent {
		t.Fatalf("pending %+v", ie.Pending)
	}
	if fake.Calls() != 1 {
		t.Fatalf("the nested agent ran before approval (%d model calls)", fake.Calls())
	}
	_ = ie.State.Approve("c1")
	res, err := r.Resume(context.Background(), boss, ie.State)
	if err != nil || res.FinalOutput != "boss done" || res.Turns != 3 {
		t.Fatalf("%v %v", res, err)
	}
}

func TestStateJSONRoundTripResumesInAnotherRunner(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	first := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: faketest.WithUsage(callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`)), 7, 3)})))
	ie := pausedRun(t, first, ag)
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	var loaded RunState
	if err := json.Unmarshal(data, &loaded); err != nil {
		t.Fatal(err)
	}
	if got := loaded.Pending(); len(got) != 1 || got[0].CallID != "c2" {
		t.Fatalf("pending after load = %+v (the decision on c1 must survive)", got)
	}
	_ = loaded.Reject("c2", "no")
	second := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.WithUsage(faketest.TextResponse("done"), 1, 1)})))
	res, err := second.Resume(context.Background(), ag, &loaded)
	if err != nil || res.FinalOutput != "done" || res.Usage.InputTokens != 8 || res.Turns != 2 {
		t.Fatalf("%v %v", res, err)
	}
	if want := []string{"t:1"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v", rec.get())
	}
}

func TestStateJSONIsStrict(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})))
	good, err := json.Marshal(pausedRun(t, r, ag).State)
	if err != nil {
		t.Fatal(err)
	}
	mutate := func(f func(m map[string]any)) []byte {
		var m map[string]any
		_ = json.Unmarshal(good, &m)
		f(m)
		b, _ := json.Marshal(m)
		return b
	}
	cases := map[string][]byte{
		"garbage":          []byte(`{`),
		"trailing":         append(slices.Clone(good), []byte(` {}`)...),
		"unknown field":    mutate(func(m map[string]any) { m["extra"] = 1 }),
		"future version":   mutate(func(m map[string]any) { m["version"] = runStateVersion + 1 }),
		"previous version": mutate(func(m map[string]any) { m["version"] = runStateVersion - 1 }),
		"no agent":         mutate(func(m map[string]any) { m["agent"] = "" }),
		"bad input index":  mutate(func(m map[string]any) { m["input_index"] = 5 }),
		"missing registry": mutate(func(m map[string]any) { m["registry"] = []any{} }),
		"no needs": mutate(func(m map[string]any) {
			pendingCallDocs(m)[0]["status"] = "ready"
		}),
		"decision on a ready call": mutate(func(m map[string]any) {
			c := pendingCallDocs(m)[0]
			c["status"], c["decision"] = "ready", map[string]any{"approved": true}
		}),
		"unknown status": mutate(func(m map[string]any) {
			pendingCallDocs(m)[0]["status"] = "approved"
		}),
		"unknown field in a call": mutate(func(m map[string]any) {
			pendingCallDocs(m)[0]["needs"] = true
		}),
		"turns below turn": mutate(func(m map[string]any) { m["turns"] = 0 }),
	}
	for name, data := range cases {
		var s RunState
		if err := s.UnmarshalJSON(data); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("%s: err = %v, want ErrInvalidRunState", name, err)
		}
	}
	var ok RunState
	if err := json.Unmarshal(good, &ok); err != nil {
		t.Fatalf("the unmodified state must load: %v", err)
	}
}

func TestResumeRejectsMismatchedAgents(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	other := mustAgent(t, "other", agent.WithModel("m"))
	if _, err := r.Resume(context.Background(), other, ie.State); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("unrelated agent: %v", err)
	}
	// A failed resume leaves the state usable.
	ok := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r2 := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("fine")})))
	if res, err := r2.Resume(context.Background(), ok, ie.State); err != nil || res.FinalOutput != "fine" {
		t.Fatalf("%v %v", res, err)
	}
}

func TestResumeAfterHandoffFindsCurrentAgent(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	worker := mustAgent(t, "worker", agent.WithModel("m"), agent.WithTools(fnTool))
	front := mustAgent(t, "front", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(worker)))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("h1", "transfer_to_worker", `{}`))},
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("worker done")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, front)
	_ = ie.State.Approve("c1")
	res, err := r.Resume(context.Background(), front, ie.State)
	if err != nil || res.FinalOutput != "worker done" || res.LastAgent != worker {
		t.Fatalf("%v %v", res, err)
	}
}

func TestSessionRunPausesWithoutWritingAndCommitsOnResume(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	r := mustRunner(t, WithProvider(fake))
	sess := session.NewMemory()

	_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("err = %v", err)
	}
	if h, _ := sess.Load(context.Background()); len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("a paused run wrote to the session: %+v", h)
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("plain Resume of a session state: %v", err)
	}
	_ = ie.State.Approve("c1")
	if _, err := r.Resume(context.Background(), ag, ie.State, WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	h, _ := sess.Load(context.Background())
	if len(h.Items) != 4 { // user, call, result, answer
		t.Fatalf("session has %d items, want 4", len(h.Items))
	}
}

func TestSessionConflictOnResume(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	r := mustRunner(t, WithProvider(fake))
	sess := session.NewMemory()
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "other writer"}}); err != nil {
		t.Fatal(err)
	}
	_ = ie.State.Approve("c1")
	_, err = r.Resume(context.Background(), ag, ie.State, WithSession(sess))
	// The conflict is found before the approved call runs, not at the commit.
	var ce *SessionCommitError
	if errors.As(err, &ce) || !errors.Is(err, session.ErrConflict) || len(rec.get()) != 0 {
		t.Fatalf("err = %v, ran = %v, want a conflict before anything ran", err, rec.get())
	}
	if ie.State.consumed {
		t.Error("the state was consumed by a resume that ran nothing")
	}
}

// A state resumed on another Session, even one at the same version, fails
// before anything runs and appends nothing.
func TestResumeOnAnotherSession(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("done")},
		faketest.Response{Response: callsResp(fc("c2", "t", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("done")})))
	seed := func(text string) session.Session {
		s := session.NewMemory()
		if _, err := s.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: text}, {Kind: items.ItemAssistant, Text: "ok"}}); err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b := seed("user A history"), seed("user B history") // same version, different content
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(a))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	var st RunState
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	before := loadAll(t, b)
	_, err = r.Resume(context.Background(), ag, &st, WithSession(b))
	if !errors.Is(err, ErrInvalidRunState) || len(rec.get()) != 0 {
		t.Fatalf("err = %v, ran = %v", err, rec.get())
	}
	if after := loadAll(t, b); len(after.Items) != len(before.Items) || after.Version != before.Version {
		t.Error("the other Session was written to")
	}
	if st.consumed {
		t.Error("the state was consumed")
	}
	// The right Session still works with the same state.
	if res, err := r.Resume(context.Background(), ag, &st, WithSession(a)); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	// A state without a well-formed digest is not loaded.
	_, err = r.Run(context.Background(), ag, items.UserMessage("again"), WithSession(a))
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	_ = ie.State.Approve("c2")
	data, _ = json.Marshal(ie.State)
	digestRe := regexp.MustCompile(`"digest":"[0-9a-f]+"`)
	if !digestRe.Match(data) {
		t.Fatal("the state JSON has no digest")
	}
	for name, doc := range map[string]string{
		"missing":    string(digestRe.ReplaceAll(data, []byte(`"x":0`))),
		"not hex":    string(digestRe.ReplaceAll(data, []byte(`"digest":"xyz"`))),
		"too short":  string(digestRe.ReplaceAll(data, []byte(`"digest":"abcd"`))),
		"upper case": digestRe.ReplaceAllStringFunc(string(data), strings.ToUpper),
	} {
		var bad RunState
		if err := json.Unmarshal([]byte(doc), &bad); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("%s digest: err = %v", name, err)
		}
	}
}

// loadHookSession counts Load calls and lets a test run code before each one.
type loadHookSession struct {
	session.Session
	loads   int
	loadErr error
	before  func()
}

func (c *loadHookSession) Load(ctx context.Context) (session.History, error) {
	c.loads++
	if c.before != nil {
		c.before()
	}
	if c.loadErr != nil {
		return session.History{}, c.loadErr
	}
	return c.Session.Load(ctx)
}

// pausedOnSession pauses a Session-backed Run on sess and returns its state.
func pausedOnSession(t *testing.T, r *Runner, sess session.Session, ag *agent.Agent) *RunState {
	t.Helper()
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	return ie.State
}

// The local validation of a resume comes first: a state that restore
// rejects never reads the Session.
func TestResumeSessionValidatesLocallyBeforeLoad(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("done")})))
	sess := &loadHookSession{Session: session.NewMemory()}
	st := pausedOnSession(t, r, sess, ag)
	sess.loads = 0

	if _, err := r.Resume(context.Background(), ag, st, WithSession(sess)); !errors.Is(err, ErrUndecidedApproval) || sess.loads != 0 {
		t.Fatalf("undecided: err = %v, loads = %d", err, sess.loads)
	}
	_ = st.Approve("c1")
	other := mustAgent(t, "other", agent.WithModel("m"))
	if _, err := r.Resume(context.Background(), other, st, WithSession(sess)); !errors.Is(err, ErrInvalidRunState) || sess.loads != 0 {
		t.Fatalf("unreachable agent: err = %v, loads = %d", err, sess.loads)
	}
	if _, err := r.ResumeStreamed(context.Background(), other, st, WithSession(sess)); !errors.Is(err, ErrInvalidRunState) || sess.loads != 0 {
		t.Fatalf("streamed, unreachable agent: err = %v, loads = %d", err, sess.loads)
	}
}

// A Load that fails leaves the state resumable and answers for the paused
// Run's usage, not for a Run inside the Session.
func TestResumeSessionLoadFailureKeepsStateAndUsage(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	resp := callsResp(fc("c1", "t", `{"n":1}`))
	resp.Usage = &model.Usage{InputTokens: 7, OutputTokens: 3, TotalTokens: 10}
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: resp}, faketest.Response{Response: faketest.TextResponse("done")})))
	sess := &loadHookSession{Session: session.NewMemory()}
	st := pausedOnSession(t, r, sess, ag)
	_ = st.Approve("c1")

	boom := errors.New("store down")
	sess.loadErr = boom
	_, err := r.Resume(context.Background(), ag, st, WithSession(sess))
	if !errors.Is(err, ErrSessionLoad) || !errors.Is(err, boom) || len(rec.get()) != 0 || st.consumed {
		t.Fatalf("err = %v, ran = %v, consumed = %v", err, rec.get(), st.consumed)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != 10 {
		t.Errorf("usage = %+v, %v; want the paused Run's", u, ok)
	}
	sess.loadErr = nil
	if res, err := r.Resume(context.Background(), ag, st, WithSession(sess)); err != nil || res.FinalOutput != "done" {
		t.Fatalf("retry: res = %v, err = %v", res, err)
	}
}

// A conflict found by the check carries the paused Run's usage too.
func TestResumeSessionConflictUsage(t *testing.T) {
	fnTool := logTool(t, &recorder{}, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	resp := callsResp(fc("c1", "t", `{"n":1}`))
	resp.Usage = &model.Usage{TotalTokens: 10}
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: resp})))
	sess := session.NewMemory()
	st := pausedOnSession(t, r, sess, ag)
	_ = st.Approve("c1")
	if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "x"}}); err != nil {
		t.Fatal(err)
	}
	_, err := r.Resume(context.Background(), ag, st, WithSession(sess))
	if u, ok := UsageFromError(err); !errors.Is(err, session.ErrConflict) || !ok || u.TotalTokens != 10 {
		t.Fatalf("err = %v, usage = %+v, %v", err, u, ok)
	}
}

// A streaming resume checks the Session when it starts, not when it is
// created, so a change in between is still found before anything runs.
func TestResumeStreamedSessionCheckedAtStart(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("done")})))
	sess := &loadHookSession{Session: session.NewMemory()}
	st := pausedOnSession(t, r, sess, ag)
	_ = st.Approve("c1")
	sess.loads = 0

	stream, err := r.ResumeStreamed(context.Background(), ag, st, WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	if sess.loads != 0 {
		t.Fatalf("the Session was read while creating the stream")
	}
	if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "other writer"}}); err != nil {
		t.Fatal(err)
	}
	events := 0
	for ev := range stream.Events() {
		if _, fin := ev.(RunFinishedEvent); !fin {
			events++ // an AgentUpdatedEvent or an item would mean the Run started
		}
	}
	if _, err := stream.Result(); !errors.Is(err, session.ErrConflict) || events != 0 || len(rec.get()) != 0 || st.consumed {
		t.Fatalf("err = %v, events = %d, ran = %v, consumed = %v", err, events, rec.get(), st.consumed)
	}
}

// A Run that pauses again keeps binding the state to the Session it first
// loaded.
func TestResumeSessionRepeatedPauseKeepsDigest(t *testing.T) {
	fnTool := logTool(t, &recorder{}, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: callsResp(fc("c2", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("done")})))
	sess := session.NewMemory()
	st := pausedOnSession(t, r, sess, ag)
	first := *st.session
	_ = st.Approve("c1")
	_, err := r.Resume(context.Background(), ag, st, WithSession(sess))
	var ie *InterruptedError
	if !errors.As(err, &ie) || ie.State.session == nil || *ie.State.session != first {
		t.Fatalf("err = %v, session = %+v, want %+v", err, ie.State.session, first)
	}
}

// The digest is taken of the stored history, whatever the Runner's limit and
// filter show the model, and a pause is bound to the Session by it.
func TestResumeSessionDigestIgnoresLimitAndFilter(t *testing.T) {
	fnTool := logTool(t, &recorder{}, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("done")})),
		WithSessionLimit(2),
		WithSessionInputFilter(func(ctx context.Context, in SessionInputData) ([]items.Item, error) {
			return nil, nil // the model sees none of the stored history
		}))
	sess := session.NewMemory()
	if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "one"}, {Kind: items.ItemAssistant, Text: "two"}, {Kind: items.ItemUser, Text: "three"}, {Kind: items.ItemAssistant, Text: "four"}}); err != nil {
		t.Fatal(err)
	}
	st := pausedOnSession(t, r, sess, ag)
	want, err := historyDigest(loadAll(t, sess).Items)
	if err != nil || st.session.digest != want {
		t.Fatalf("digest = %q, want %q (%v)", st.session.digest, want, err)
	}
	_ = st.Approve("c1")
	if res, err := r.Resume(context.Background(), ag, st, WithSession(sess)); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res = %v, err = %v", res, err)
	}
}

// Two empty Sessions are indistinguishable by version and digest; the state
// is not bound to a Session's identity.
func TestResumeSessionTwoEmptySessionsAreInterchangeable(t *testing.T) {
	fnTool := logTool(t, &recorder{}, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("done")})))
	st := pausedOnSession(t, r, session.NewMemory(), ag)
	_ = st.Approve("c1")
	if _, err := r.Resume(context.Background(), ag, st, WithSession(session.NewMemory())); err != nil {
		t.Fatalf("documented limit: %v", err)
	}
}

func TestStreamedPauseAndResume(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	r := mustRunner(t, WithProvider(fake))
	stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	var requested []tool.ApprovalRequest
	for ev := range stream.Events() {
		if e, ok := ev.(ApprovalRequestedEvent); ok {
			requested = append(requested, e.Request)
		}
	}
	res, err := stream.Result()
	var ie *InterruptedError
	if res != nil || !errors.As(err, &ie) || len(requested) != 1 || requested[0].CallID != "c1" {
		t.Fatalf("%v %v %v", res, err, requested)
	}
	_ = ie.State.Approve("c1")
	rs, err := r.ResumeStreamed(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	for range rs.Events() {
	}
	if res, err := rs.Result(); err != nil || res.FinalOutput != "done" {
		t.Fatalf("%v %v", res, err)
	}
	assertNoLeftoverGoroutines(t)
}

func TestStreamedPauseSurvivesConsumerStop(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	r := mustRunner(t, WithProvider(fake))
	stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	for ev := range stream.Events() {
		if _, ok := ev.(ApprovalRequestedEvent); ok {
			break // ask a person before reading further
		}
	}
	res, err := stream.Result()
	var ie *InterruptedError
	if res != nil || !errors.Is(err, ErrStreamClosed) || !errors.As(err, &ie) {
		t.Fatalf("%v %v", res, err)
	}
	if len(ie.Pending) != 2 {
		t.Fatalf("pending = %v", ie.Pending)
	}
	_ = ie.State.Approve("c1")
	_ = ie.State.Approve("c2")
	res, err = r.Resume(context.Background(), ag, ie.State)
	if err != nil || res.FinalOutput != "done" {
		t.Fatalf("%v %v", res, err)
	}
	assertNoLeftoverGoroutines(t)
}

func TestResumeFailureBeforeTheBatchKeepsTheState(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	r := mustRunner(t, WithProvider(fake))
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	_ = ie.State.Approve("c1")

	// A context that is already done: nothing runs, the state stays usable.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := r.Resume(ctx, ag, ie.State); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
	// An Agent whose tools no longer fit the batch: same.
	other := mustAgent(t, "a", agent.WithModel("m"))
	if _, err := r.Resume(context.Background(), other, ie.State); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("err = %v", err)
	}
	if len(rec.log) != 0 {
		t.Fatalf("ran %v", rec.log)
	}
	res, err := r.Resume(context.Background(), ag, ie.State)
	if err != nil || res.FinalOutput != "done" {
		t.Fatalf("%v %v", res, err)
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("second resume: %v", err)
	}
}

func TestStateJSONRejectsInconsistentBatchAndSession(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`), fc("c2", "t", `{"n":2}`))})))
	sess := session.NewMemory()
	if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "earlier"}}); err != nil {
		t.Fatal(err)
	}
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	good, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	mutate := func(f func(m map[string]any)) []byte {
		var m map[string]any
		_ = json.Unmarshal(good, &m)
		f(m)
		b, _ := json.Marshal(m)
		return b
	}
	cases := map[string][]byte{
		"a call item twice": mutate(func(m map[string]any) {
			list := m["pending"].(map[string]any)["items"].([]any)
			for i, it := range list {
				if it.(map[string]any)["kind"] == string(items.ItemToolCall) {
					list[i] = list[0]
				}
			}
		}),
		"session base off the input": mutate(func(m map[string]any) {
			m["session"].(map[string]any)["base"] = 0
		}),
	}
	for name, data := range cases {
		if string(data) == string(good) {
			t.Fatalf("%s: the mutation changed nothing", name)
		}
		var s RunState
		if err := s.UnmarshalJSON(data); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("%s: err = %v, want ErrInvalidRunState", name, err)
		}
	}
	var ok RunState
	if err := json.Unmarshal(good, &ok); err != nil {
		t.Fatalf("the unmodified state must load: %v", err)
	}
}

func TestStateJSONKeepsHTMLCharactersInRawJSON(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})))
	_, err := r.Run(context.Background(), ag, items.UserMessage("a<b&c"))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	b, err := ie.State.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(b, []byte(`a<b&c`)) || bytes.Contains(b, []byte(`\u003c`)) {
		t.Fatalf("%s", b)
	}
	var s RunState
	if err := s.UnmarshalJSON(b); err != nil {
		t.Fatal(err)
	}
}

// A state holds the Run's history: printing and logging it, as a pointer or
// as a value, show a summary. The tool arguments carry a secret that fmt
// would print as byte values, so the check also looks for those.
func TestRunStateDoesNotPrintContent(t *testing.T) {
	risky, err := tool.FunctionOf("risky", "risky",
		json.RawMessage(`{"type":"object","properties":{"token":{"type":"string"}}}`),
		func(context.Context, struct {
			Token string `json:"token"`
		}) (string, error) {
			return "done", nil
		}, tool.WithNeedsApproval(tool.RequireApproval()))
	if err != nil {
		t.Fatal(err)
	}
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	args := `{"token":"SECRET-ARGUMENT"}`
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", args))})))
	_, err = r.Run(context.Background(), ag, items.UserMessage("SECRET-INPUT"))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("err = %v", err)
	}
	_ = ie.State.Reject("c1", "SECRET-REASON")
	want := ie.State.String()

	// "SECRET" as the byte values fmt prints for a json.RawMessage.
	leaks := func(got string) bool {
		return strings.Contains(got, "SECRET") || strings.Contains(got, "83 69 67 82 69 84")
	}
	for _, format := range []string{"%v", "%+v", "%#v", "%s"} {
		if got := fmt.Sprintf(format, ie.State); got != want {
			t.Errorf("%s of the pointer = %q, want %q", format, got, want)
		}
		if got := fmt.Sprintf(format, *ie.State); got != want {
			t.Errorf("%s of the value = %q, want %q", format, got, want)
		}
	}
	for _, format := range []string{"%v", "%+v", "%#v", "%s"} {
		if got := fmt.Sprintf(format, ie); got != ie.Error() {
			t.Errorf("%s of the error = %q, want %q", format, got, ie.Error())
		}
	}

	for name, handler := range map[string]func(*strings.Builder) slog.Handler{
		"json": func(b *strings.Builder) slog.Handler { return slog.NewJSONHandler(b, nil) },
		"text": func(b *strings.Builder) slog.Handler { return slog.NewTextHandler(b, nil) },
	} {
		var buf strings.Builder
		slog.New(handler(&buf)).Info("paused", "state", ie.State)
		if leaks(buf.String()) || !strings.Contains(buf.String(), "1 of 1 pending calls decided") {
			t.Errorf("slog %s handler, pointer: %s", name, buf.String())
		}
		// A value is never printed as content; the JSON handler shows none.
		buf.Reset()
		slog.New(handler(&buf)).Info("paused", "state", *ie.State)
		if leaks(buf.String()) {
			t.Errorf("slog %s handler, value: %s", name, buf.String())
		}
	}

	if !strings.Contains(want, `agent "a"`) || !strings.Contains(want, "1 of 1 pending calls decided") ||
		!strings.Contains(want, "1 model attempts") {
		t.Errorf("summary = %s", want)
	}
	// The stored form is unchanged.
	if data, err := json.Marshal(ie.State); err != nil || !strings.Contains(string(data), "SECRET-INPUT") ||
		!strings.Contains(string(data), "SECRET-ARGUMENT") {
		t.Errorf("MarshalJSON lost the history: %v", err)
	}

	// A nil state is printed by fmt and slog themselves.
	var nilState *RunState
	if got := fmt.Sprintf("%v", nilState); got == "" {
		t.Error("nil state prints nothing")
	}
	for _, h := range []func(*strings.Builder) slog.Handler{
		func(b *strings.Builder) slog.Handler { return slog.NewJSONHandler(b, nil) },
		func(b *strings.Builder) slog.Handler { return slog.NewTextHandler(b, nil) },
	} {
		var buf strings.Builder
		slog.New(h(&buf)).Info("paused", "state", nilState)
		if strings.Contains(buf.String(), "panicked") || !strings.Contains(buf.String(), "runner.RunState(nil)") {
			t.Errorf("slog of a nil state: %s", buf.String())
		}
	}
}

// A pause returned by another Run, wrapped by a provider, is not this Run's
// pause: it is not bound to this Run's Session.
func TestSessionDoesNotRebindWrappedInterruption(t *testing.T) {
	inner := &InterruptedError{State: &RunState{}}
	wrapped := fmt.Errorf("provider: %w", inner)
	loaded := []items.Item{{Kind: items.ItemUser, Text: "x"}}
	if got := pauseSession(wrapped, 1, 2, loaded); got != wrapped || inner.State.session != nil {
		t.Fatalf("pauseSession rebound a wrapped interruption: %v, %+v", got, inner.State.session)
	}
	keepSession(wrapped, sessionInfo{base: 1, version: 2, digest: "d"})
	if inner.State.session != nil {
		t.Fatal("keepSession rebound a wrapped interruption")
	}
	own := &InterruptedError{State: &RunState{}}
	if got := pauseSession(own, 1, 2, loaded); got != error(own) || own.State.session == nil || own.State.session.version != 2 {
		t.Fatalf("own interruption not bound: %v, %+v", got, own.State.session)
	}
}

// pendingCallDocs returns the calls of the paused batch of a decoded state
// document, for tests that change them.
func pendingCallDocs(m map[string]any) []map[string]any {
	var out []map[string]any
	for _, c := range m["pending"].(map[string]any)["calls"].([]any) {
		out = append(out, c.(map[string]any))
	}
	return out
}

// mutatePending decodes a state, lets f change its paused calls, and
// encodes it again.
func mutatePending(t *testing.T, data []byte, f func(calls []map[string]any)) []byte {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal(err)
	}
	f(pendingCallDocs(m))
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
