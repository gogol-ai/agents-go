package runner

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// tokens returns r reporting total input tokens and no output tokens, so
// its total is exactly total.
func tokens(r faketest.Response, total int64) faketest.Response { return withUsage(r, total, 0) }

// noUsage returns r with no usage reported.
func noUsage(r faketest.Response) faketest.Response {
	r.Response.Usage = nil
	return r
}

// wantTokenBudget fails unless err is the token-budget error carrying total
// accounted tokens.
func wantTokenBudget(t *testing.T, err error, total int64) {
	t.Helper()
	if !errors.Is(err, ErrTokenBudgetExceeded) {
		t.Fatalf("err = %v, want ErrTokenBudgetExceeded", err)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != total {
		t.Errorf("usage from error = %+v, %v; want total %d", u, ok, total)
	}
}

func TestMaxTotalTokensOption(t *testing.T) {
	fake := faketest.New()
	if r := mustRunner(t, WithProvider(fake)); r.config.MaxTotalTokens != 0 {
		t.Errorf("default = %d, want unlimited", r.config.MaxTotalTokens)
	}
	if r := mustRunner(t, WithProvider(fake), WithMaxTotalTokens(1000)); r.config.MaxTotalTokens != 1000 {
		t.Errorf("set = %d", r.config.MaxTotalTokens)
	}
	for _, n := range []int64{0, -1} {
		if _, err := New(WithProvider(fake), WithMaxTotalTokens(n)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%d: %v", n, err)
		}
	}
}

func TestTokenBudgetBoundaries(t *testing.T) {
	cases := map[string]struct {
		first     int64
		wantCalls int
		wantErr   bool
	}{
		"below the limit":   {999, 2, false},
		"exactly the limit": {1000, 1, true},
		"over the limit":    {1200, 1, true},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			var n atomic.Int32
			a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
			fake := faketest.New(tokens(calls(hcall("c1", "t")), c.first), tokens(text("done"), 1))
			res, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000))
			if c.wantErr {
				wantTokenBudget(t, err, c.first)
				if res != nil {
					t.Errorf("res = %v", res)
				}
			} else if err != nil || res.FinalOutput != "done" {
				t.Fatalf("res=%v err=%v", res, err)
			}
			// The response that reached or crossed the limit is used: its tool runs.
			if fake.Calls() != c.wantCalls || n.Load() != 1 {
				t.Errorf("provider calls = %d, tool runs = %d; want %d and 1", fake.Calls(), n.Load(), c.wantCalls)
			}
		})
	}
}

func TestTokenBudgetFinalAnswerCrossingTheLimit(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	res, err := runWith(t, faketest.New(tokens(text("done"), 1200)), a, "hi", WithMaxTotalTokens(1000))
	if err != nil || res.FinalOutput != "done" || res.Usage.TotalTokens != 1200 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

func TestTokenBudgetToolUseBehaviorEndsTheRun(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithToolUseBehavior(agent.StopOnFirstTool()),
		agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(tokens(calls(hcall("c1", "t")), 1200), text("never"))
	res, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000))
	if err != nil || res.FinalOutput != "ok" || fake.Calls() != 1 {
		t.Fatalf("res=%v err=%v calls=%d", res, err, fake.Calls())
	}
}

func TestTokenBudgetRefusedBeforeModelHooks(t *testing.T) {
	var starts int
	h := hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error {
		starts++
		if starts > 1 {
			return errors.New("start hook ran for a refused call")
		}
		return nil
	}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
	fake := faketest.New(tokens(calls(hcall("c1", "t")), 1000), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000), WithRunHooks(h))
	wantTokenBudget(t, err, 1000)
	if starts != 1 {
		t.Errorf("model start hook ran %d times", starts)
	}
	if !strings.Contains(err.Error(), "1000 tokens used, limit is 1000") {
		t.Errorf("message = %q", err)
	}
}

func TestTokenBudgetNestedExhaustionIsFatal(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(countingTool(t, "c_tool", new(atomic.Int32))))
	for name, policy := range policies {
		t.Run(name, func(t *testing.T) {
			var pTool atomic.Int32
			parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithToolUseBehavior(agent.StopOnFirstTool()),
				agent.WithTools(countingTool(t, "p_tool", &pTool)),
				agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
			fake := routedProvider(map[string][]faketest.Response{
				"p": {tokens(calls(atcall("p1", "ask_c", "q"), hcall("p2", "p_tool")), 400), text("never")},
				"c": {tokens(calls(hcall("c1", "c_tool")), 600), text("never")},
			})
			res, err := runWith(t, fake, parent, "hi", WithMaxTotalTokens(1000), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			wantTokenBudget(t, err, 1000)
			if errors.Is(err, ErrAgentToolFailed) || res != nil {
				t.Fatalf("res = %v, err = %v: the nested refusal must fail the root Run as it is", res, err)
			}
			if pTool.Load() != 0 {
				t.Errorf("parent tool ran after the fatal error")
			}
		})
	}
}

func TestTokenBudgetIsNotATurnLimit(t *testing.T) {
	var handled bool
	handler := func(context.Context, RecoveryInput) (RecoveryDecision, error) {
		handled = true
		return RecoveryDecision{Recover: true, Output: "handled"}, nil
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
	fake := faketest.New(tokens(calls(hcall("c1", "t")), 1000), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000), WithRecoveryHandler(handler))
	wantTokenBudget(t, err, 1000)
	if handled {
		t.Error("the max-turns handler handled the token budget")
	}
}

func TestTokenBudgetOlderLimitsComeFirst(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
	fake := faketest.New(tokens(calls(hcall("c1", "t")), 1000), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000), WithMaxModelAttempts(1), WithMaxTotalTurns(1))
	if !errors.Is(err, ErrTotalTurnsExceeded) || errors.Is(err, ErrModelAttemptsExceeded) || errors.Is(err, ErrTokenBudgetExceeded) {
		t.Fatalf("err = %v, want the total turn limit alone", err)
	}
	fake = faketest.New(tokens(calls(hcall("c1", "t")), 1000), text("never"))
	_, err = runWith(t, fake, a, "hi", WithMaxTotalTokens(1000), WithMaxModelAttempts(1))
	if !errors.Is(err, ErrModelAttemptsExceeded) || errors.Is(err, ErrTokenBudgetExceeded) {
		t.Fatalf("err = %v, want the attempt limit alone", err)
	}
}

func TestTokenBudgetSharedWithHandoffs(t *testing.T) {
	a, _ := pair(t, new(atomic.Int32), new(atomic.Int32))
	fake := faketest.New(tokens(calls(hcall("h1", "transfer_to_b")), 1000), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000))
	wantTokenBudget(t, err, 1000)
	if fake.Calls() != 1 {
		t.Errorf("calls = %d: the handed-off Agent shares the budget", fake.Calls())
	}
}

func TestTokenBudgetUnaccountedUsage(t *testing.T) {
	cases := map[string]struct {
		script    []faketest.Response
		limit     int64
		wantCalls int
		wantErr   bool
	}{
		"no usage under a limit":   {[]faketest.Response{noUsage(calls(hcall("c1", "t"))), tokens(text("done"), 1)}, 1000, 1, true},
		"no usage without a limit": {[]faketest.Response{noUsage(calls(hcall("c1", "t"))), tokens(text("done"), 1)}, 0, 2, false},
		"zero usage is accounted":  {[]faketest.Response{withUsage(calls(hcall("c1", "t")), 0, 0), tokens(text("done"), 1)}, 1000, 2, false},
		"partly reported usage": {[]faketest.Response{tokens(calls(hcall("c0", "t")), 10),
			noUsage(calls(hcall("c1", "t"))), text("never")}, 1000, 2, true},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
			fake := faketest.New(c.script...)
			var opts []Option
			if c.limit > 0 {
				opts = append(opts, WithMaxTotalTokens(c.limit))
			}
			res, err := runWith(t, fake, a, "hi", opts...)
			if c.wantErr {
				if !errors.Is(err, ErrTokenBudgetExceeded) || !strings.Contains(err.Error(), "not reported or was invalid") {
					t.Fatalf("err = %v", err)
				}
			} else if err != nil || res.FinalOutput != "done" {
				t.Fatalf("res=%v err=%v", res, err)
			}
			if fake.Calls() != c.wantCalls {
				t.Errorf("calls = %d, want %d", fake.Calls(), c.wantCalls)
			}
		})
	}
}

func TestTokenBudgetFinalAnswerWithoutUsage(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	res, err := runWith(t, faketest.New(noUsage(text("done"))), a, "hi", WithMaxTotalTokens(1000))
	if err != nil || res.FinalOutput != "done" || res.Usage != (model.Usage{}) {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

func TestTokenBudgetInvalidUsageInAbsorbedNestedExecution(t *testing.T) {
	f := newFamily(t)
	bad := calls(hcall("c1", "c_tool"))
	bad.Response.Usage = &model.Usage{InputTokens: 5, OutputTokens: -1}
	script := func() *faketest.Provider {
		return routedProvider(map[string][]faketest.Response{
			"p": {tokens(calls(atcall("p1", "ask_c", "q")), 10), tokens(text("done"), 1)},
			"c": {bad},
		})
	}
	// Without a limit the nested failure becomes a tool result and the Run completes.
	if res, err := runWith(t, script(), f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})); err != nil || res.FinalOutput != "done" {
		t.Fatalf("no limit: res=%v err=%v", res, err)
	}
	// Under a limit the parent's next call is refused.
	fake := script()
	_, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}), WithMaxTotalTokens(1000))
	if !errors.Is(err, ErrTokenBudgetExceeded) {
		t.Fatalf("err = %v", err)
	}
	if got := len(requestsFor(fake, "p")); got != 1 {
		t.Errorf("parent calls = %d, want 1", got)
	}
}

func TestTokenBudgetSaturatedTotal(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
	fake := faketest.New(withUsage(calls(hcall("c1", "t")), math.MaxInt64, 1), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(math.MaxInt64))
	wantTokenBudget(t, err, math.MaxInt64)
}

func TestTokenBudgetForbidsInvalidOutputRetry(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(tokens(text(badWeather), 1200), text(validWeather))
	_, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(2), WithMaxTotalTokens(1000))
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, a.ID())
	if errors.Is(err, ErrTokenBudgetExceeded) || fake.Calls() != 1 {
		t.Errorf("err = %v, calls = %d: no retry, and the rejection goes on as without retries", err, fake.Calls())
	}
	// The invalid-final-output handler still applies.
	fake = faketest.New(tokens(text(badWeather), 1200), text(validWeather))
	res, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(2), WithMaxTotalTokens(1000),
		WithRecoveryHandler(func(context.Context, RecoveryInput) (RecoveryDecision, error) {
			return RecoveryDecision{Recover: true, Output: validWeather}, nil
		}))
	if err != nil || !errors.Is(res.Recovered, output.ErrInvalidFinal) || fake.Calls() != 1 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
}

func TestTokenBudgetCountsDiscardedResponse(t *testing.T) {
	answered := make(chan struct{})
	g, err := guardrail.NewInput("slow", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		<-answered
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	first := tokens(text("never accepted"), 800)
	first.BeforeReturn = func() { close(answered) }
	_, err = runWith(t, faketest.New(first), a, "hi", WithMaxTotalTokens(1000))
	if !errors.Is(err, guardrail.ErrInputTripwire) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != 800 {
		t.Errorf("usage = %+v, %v", u, ok)
	}
}

func TestOverrideMaxTotalTokens(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
	run := func(r *Runner, opts ...RunOption) (*faketest.Provider, error) {
		fake := faketest.New(tokens(calls(hcall("c1", "t")), 5000), tokens(text("done"), 1))
		eff := *r
		eff.provider = fake
		_, err := eff.Run(context.Background(), a, items.UserMessage("hi"), opts...)
		return fake, err
	}
	plain := mustRunner(t, WithProvider(faketest.New()))
	if _, err := run(plain, OverrideMaxTotalTokens(5000)); !errors.Is(err, ErrTokenBudgetExceeded) {
		t.Fatalf("override on a Runner without a limit: %v", err)
	}
	if _, err := run(plain); err != nil {
		t.Fatalf("the override must not change the Runner: %v", err)
	}
	limited := mustRunner(t, WithProvider(faketest.New()), WithMaxTotalTokens(1000))
	if _, err := run(limited, OverrideMaxTotalTokens(10000)); err != nil {
		t.Fatalf("override replacing a smaller limit: %v", err)
	}
	for name, opts := range map[string][]RunOption{
		"zero":  {OverrideMaxTotalTokens(0)},
		"twice": {OverrideMaxTotalTokens(10), OverrideMaxTotalTokens(20)},
	} {
		fake, err := run(plain, opts...)
		if !errors.Is(err, ErrInvalidRunOption) || fake.Calls() != 0 {
			t.Errorf("%s: err = %v, calls = %d", name, err, fake.Calls())
		}
	}
}

func TestTokenBudgetStreamingWithSession(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(tokens(calls(hcall("c1", "t")), 1000), text("never"))
	r := mustRunner(t, WithProvider(fake), WithMaxTotalTokens(1000))
	sess := session.NewMemory()
	stream, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"), WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	for range stream.Events() {
	}
	_, err = stream.Result()
	wantTokenBudget(t, err, 1000)
	if n.Load() != 1 || fake.Calls() != 1 {
		t.Errorf("tool runs = %d, calls = %d", n.Load(), fake.Calls())
	}
	if got, _ := sess.Load(context.Background()); len(got.Items) != 0 {
		t.Errorf("a failed Run wrote %d items", len(got.Items))
	}
}

func TestTokenBudgetWithConcurrentTools(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t1", &n), countingTool(t, "t2", &n)))
	fake := faketest.New(tokens(calls(hcall("c1", "t1"), hcall("c2", "t2")), 1200), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxTotalTokens(1000), WithToolConcurrency(2))
	wantTokenBudget(t, err, 1200)
	if n.Load() != 2 {
		t.Errorf("tool runs = %d: the whole batch of the crossing response runs", n.Load())
	}
}

func TestTokenBudgetConcurrentRunsAreIsolated(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", new(atomic.Int32))))
	// Every Run's script spends 600 tokens and then finishes; a shared
	// budget would refuse the later Runs.
	answer := tokens(text("done"), 600).Response
	provider := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) { return answer, nil })
	r := mustRunner(t, WithProvider(provider), WithMaxTotalTokens(1000))
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
			errs <- err
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Errorf("err = %v", err)
		}
	}
}

// pausedUnderBudget pauses a Run whose first response asks for an approved
// tool and reports usage u (nil for none), and returns its state as JSON.
func pausedUnderBudget(t *testing.T, ag *agent.Agent, u *model.Usage, opts ...Option) []byte {
	t.Helper()
	first := faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))}
	first.Response.Usage = u
	r := mustRunner(t, append([]Option{WithProvider(faketest.New(first))}, opts...)...)
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func loadState(t *testing.T, data []byte) *RunState {
	t.Helper()
	var st RunState
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	return &st
}

func TestTokenBudgetAcrossPause(t *testing.T) {
	rec := &recorder{}
	ag := mustAgent(t, "a", agent.WithModel("m"),
		agent.WithTools(logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))))
	resume := func(data []byte, ropts []RunOption, opts ...Option) (*faketest.Provider, *agent.Result, error) {
		fake := faketest.New(tokens(text("done"), 1))
		r := mustRunner(t, append([]Option{WithProvider(fake)}, opts...)...)
		res, err := r.Resume(context.Background(), ag, loadState(t, data), ropts...)
		return fake, res, err
	}

	t.Run("smaller limit than what was spent", func(t *testing.T) {
		data := pausedUnderBudget(t, ag, usage(2000, 0), WithMaxTotalTokens(10000))
		fake, _, err := resume(data, nil, WithMaxTotalTokens(1500))
		wantTokenBudget(t, err, 2000)
		if fake.Calls() != 0 {
			t.Errorf("calls = %d", fake.Calls())
		}
	})
	t.Run("unaccounted usage recorded without a limit", func(t *testing.T) {
		data := pausedUnderBudget(t, ag, nil)
		if !strings.Contains(string(data), `"usage_unaccounted":true`) {
			t.Fatalf("state JSON lacks the record: %s", data)
		}
		if _, _, err := resume(data, []RunOption{OverrideMaxTotalTokens(1000)}); !errors.Is(err, ErrTokenBudgetExceeded) {
			t.Fatalf("resume with an override: %v", err)
		}
		if _, res, err := resume(data, nil); err != nil || res.FinalOutput != "done" {
			t.Fatalf("resume without a limit: res=%v err=%v", res, err)
		}
	})
	t.Run("states without the record", func(t *testing.T) {
		data := pausedUnderBudget(t, ag, usage(10, 0))
		if strings.Contains(string(data), "usage_unaccounted") {
			t.Fatalf("record written for accounted usage: %s", data)
		}
		if _, res, err := resume(data, nil, WithMaxTotalTokens(1000)); err != nil || res.FinalOutput != "done" {
			t.Fatalf("res=%v err=%v", res, err)
		}
	})
}

func TestTokenBudgetAcrossSeveralPauses(t *testing.T) {
	rec := &recorder{}
	ag := mustAgent(t, "a", agent.WithModel("m"),
		agent.WithTools(logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))))
	pause := func(call string) faketest.Response {
		r := faketest.Response{Response: callsResp(fc(call, "risky", `{"n":1}`))}
		r.Response.Usage = usage(600, 0)
		return r
	}
	r := mustRunner(t, WithProvider(faketest.New(pause("c1"))), WithMaxTotalTokens(10000))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	st := loadState(t, mustJSON(t, ie.State))

	r = mustRunner(t, WithProvider(faketest.New(pause("c2"))), WithMaxTotalTokens(1000))
	_, err := r.Resume(context.Background(), ag, st)
	var second *InterruptedError
	if !errors.As(err, &second) {
		t.Fatalf("second pause: %v", err)
	}
	if second.State.cp.Usage.Total != 1200 {
		t.Fatalf("carried usage = %+v", second.State.cp.Usage)
	}
	_ = second.State.Approve("c2")
	fake := faketest.New(text("never"))
	_, err = mustRunner(t, WithProvider(fake), WithMaxTotalTokens(1000)).
		Resume(context.Background(), ag, loadState(t, mustJSON(t, second.State)))
	wantTokenBudget(t, err, 1200)
	if fake.Calls() != 0 {
		t.Errorf("calls = %d", fake.Calls())
	}
}

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return data
}
