package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

func TestUsageFromErrorOfFailedRun(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	bad := withUsage(calls(call("c2", "nope", `{}`)), 7, 3)
	fake := faketest.New(withUsage(calls(hcall("c1", "t")), 10, 5), bad)
	res, err := runWith(t, fake, a, "hi")
	if res != nil || !errors.Is(err, ErrToolNotFound) {
		t.Fatalf("res=%v err=%v", res, err)
	}
	u, ok := UsageFromError(err)
	if !ok || u != (model.Usage{InputTokens: 17, OutputTokens: 8, TotalTokens: 25}) {
		t.Fatalf("usage = %+v, %v", u, ok)
	}
	if got := err.Error(); got == "" || errors.Unwrap(err) == nil || errors.Unwrap(err).Error() != got {
		t.Errorf("wrapper is not transparent: %q", got)
	}
}

func TestUsageFromErrorNestedAndHandoff(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {withUsage(calls(atcall("p1", "ask_c", "q")), 60, 10), withUsage(calls(call("p2", "nope", `{}`)), 25, 5)},
		"c": {withUsage(calls(hcall("c1", "c_tool")), 20, 5), withUsage(text("answer"), 10, 5)},
	})
	_, err := runWith(t, fake, f.p, "hi")
	if !errors.Is(err, ErrToolNotFound) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 115, OutputTokens: 25, TotalTokens: 140}) {
		t.Fatalf("usage = %+v, %v", u, ok)
	}
}

func TestUsageFromErrorStreamed(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	s := faketest.CallsStream(call("c1", "nope", `{}`))
	s.Response.Usage = usage(40, 4)
	stream := mustStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(s))), a, "hi")
	collect(stream)
	_, err := stream.Result()
	if !errors.Is(err, ErrToolNotFound) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 40, OutputTokens: 4, TotalTokens: 44}) {
		t.Fatalf("usage = %+v, %v", u, ok)
	}
}

func TestUsageFromErrorKeepsErrorTypes(t *testing.T) {
	t.Run("interrupted", func(t *testing.T) {
		risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
		ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
		fake := faketest.New(withUsage(calls(call("c1", "risky", `{"n":1}`)), 9, 1))
		_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
		ie, ok := err.(*InterruptedError)
		if !ok {
			t.Fatalf("err is %T, want an unwrapped *InterruptedError", err)
		}
		_ = ie
		if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 9, OutputTokens: 1, TotalTokens: 10}) {
			t.Fatalf("usage = %+v, %v", u, ok)
		}
	})
	t.Run("session commit", func(t *testing.T) {
		s := newHookSession()
		s.appendErr = errors.New("disk full")
		r := mustRunner(t, WithProvider(faketest.New(withUsage(text("answer"), 12, 8))))
		_, err := runSession(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "hi")
		if _, ok := err.(*SessionCommitError); !ok {
			t.Fatalf("err is %T, want an unwrapped *SessionCommitError", err)
		}
		if u, ok := UsageFromError(err); !ok || u.TotalTokens != 20 {
			t.Fatalf("usage = %+v, %v", u, ok)
		}
	})
}

func TestUsageFromErrorAbsent(t *testing.T) {
	if _, ok := UsageFromError(nil); ok {
		t.Error("nil error carries usage")
	}
	if _, ok := UsageFromError(errors.New("x")); ok {
		t.Error("foreign error carries usage")
	}
	a := mustAgent(t, "a", agent.WithModel("m"))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := mustRunner(t, WithProvider(faketest.New(text("x")))).Run(ctx, a, items.UserMessage("hi"))
	if err == nil {
		t.Fatal("cancelled Run succeeded")
	}
	if u, ok := UsageFromError(err); ok {
		t.Errorf("a Run that never started has usage %+v", u)
	}
}

// A tool that runs an independent Run and returns its error must not hide the
// parent's own usage.
func TestUsageFromErrorIgnoresIndependentNestedRun(t *testing.T) {
	inner := mustAgent(t, "inner", agent.WithModel("i"))
	innerRunner := mustRunner(t, WithProvider(faketest.New(
		withUsage(calls(call("x", "nope", `{}`)), 300, 200))))
	fnTool, err := tool.FunctionOf("sub", "d", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) {
			_, err := innerRunner.Run(ctx, inner, items.UserMessage("go"))
			return "", fmt.Errorf("inner: %w", err)
		})
	if err != nil {
		t.Fatal(err)
	}
	outer := mustAgent(t, "outer", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(withUsage(calls(call("c1", "sub", `{}`)), 7000, 3000))
	_, err = runWith(t, fake, outer, "hi")
	if !errors.Is(err, tool.ErrExecution) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 7000, OutputTokens: 3000, TotalTokens: 10000}) {
		t.Fatalf("usage = %+v, %v; want the parent's 10000", u, ok)
	}
}

// A handler that returns the *InterruptedError of an independent Run keeps
// the failed parent's usage, not the pause's.
func TestUsageFromErrorWithWrappedInterruption(t *testing.T) {
	risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	inner := mustAgent(t, "inner", agent.WithModel("i"), agent.WithTools(risky))
	innerRunner := mustRunner(t, WithProvider(faketest.New(
		withUsage(calls(call("c", "risky", `{"n":1}`)), 300, 200))))
	fnTool, err := tool.FunctionOf("sub", "d", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) {
			_, err := innerRunner.Run(ctx, inner, items.UserMessage("go"))
			return "", fmt.Errorf("inner: %w", err)
		})
	if err != nil {
		t.Fatal(err)
	}
	outer := mustAgent(t, "outer", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(withUsage(calls(call("c1", "sub", `{}`)), 70, 30))
	_, err = runWith(t, fake, outer, "hi")
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != 100 {
		t.Fatalf("usage = %+v, %v; want the parent's 100", u, ok)
	}
}

func TestUsageFromErrorWhenTheConsumerStopsEarly(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	s := faketest.TextStream("do", "ne")
	s.Response.Usage = usage(40, 4)
	// The consumer leaves at the first item event, after the model answered.
	stream := mustStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(s))), a, "hi")
	for ev := range stream.Events() {
		if _, ok := ev.(ItemEvent); ok {
			break
		}
	}
	_, err := stream.Result()
	if !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 40, OutputTokens: 4, TotalTokens: 44}) {
		t.Fatalf("usage = %+v, %v: the answer's tokens were spent", u, ok)
	}

	// Leaving at an approval request keeps the interruption and its usage.
	risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	p := mustAgent(t, "p", agent.WithModel("m"), agent.WithTools(risky))
	cs := faketest.CallsStream(call("c1", "risky", `{"n":1}`))
	cs.Response.Usage = usage(9, 1)
	stream = mustStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(cs))), p, "go")
	for ev := range stream.Events() {
		if _, ok := ev.(ApprovalRequestedEvent); ok {
			break
		}
	}
	_, err = stream.Result()
	var ie *InterruptedError
	if !errors.Is(err, ErrStreamClosed) || !errors.As(err, &ie) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != 10 {
		t.Fatalf("usage = %+v, %v", u, ok)
	}
}

func TestUsageFromErrorWhenTheContextEndsAfterTheLastEvent(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	s := faketest.TextStream("do", "ne")
	s.Response.Usage = usage(40, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stream, err := mustRunner(t, WithProvider(faketest.NewStreaming(s))).RunStreamed(ctx, a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for ev := range stream.Events() {
		if ie, ok := ev.(ItemEvent); ok && ie.Item.Kind == items.ItemAssistant {
			cancel() // the consumer's last act
		}
	}
	_, err = stream.Result()
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != 44 {
		t.Fatalf("usage = %+v, %v: the Run had finished and its tokens were spent", u, ok)
	}
}

// A Run that fails before it starts carries no usage; one whose context was
// already done never got a response, so it reports none.
func TestUsageFromErrorBeforeTheRunStarts(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(faketest.New(text("x"))))
	if _, err := r.Run(context.Background(), nil, items.UserMessage("hi")); err == nil {
		t.Fatal("a nil Agent ran")
	} else if u, ok := UsageFromError(err); ok {
		t.Errorf("a Run that never started has usage %+v", u)
	}
	done, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := r.Run(done, a, items.UserMessage("hi"))
	if u, ok := UsageFromError(err); !errors.Is(err, context.Canceled) || ok {
		t.Errorf("Run: err=%v usage=%+v ok=%v", err, u, ok)
	}
	stream, serr := r.RunStreamed(done, a, items.UserMessage("hi"))
	if serr != nil {
		t.Fatal(serr)
	}
	collect(stream)
	_, err = stream.Result()
	if u, ok := UsageFromError(err); !errors.Is(err, context.Canceled) || ok {
		t.Errorf("RunStreamed: err=%v usage=%+v ok=%v", err, u, ok)
	}
}

func TestUsageFromErrorAfterResume(t *testing.T) {
	risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	r := mustRunner(t, WithProvider(faketest.New(withUsage(calls(call("c1", "risky", `{"n":1}`)), 9, 1))))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	fake := faketest.New(withUsage(calls(call("c2", "nope", `{}`)), 20, 5))
	_, err := mustRunner(t, WithProvider(fake)).Resume(context.Background(), ag, ie.State)
	if !errors.Is(err, ErrToolNotFound) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 29, OutputTokens: 6, TotalTokens: 35}) {
		t.Fatalf("usage = %+v, %v: want what was spent before and after the pause", u, ok)
	}
}

func TestUsageFromErrorAfterARealHandoff(t *testing.T) {
	var n atomic.Int32
	a, _ := pair(t, &n, &n)
	fake := routedProvider(map[string][]faketest.Response{
		"model-a": {withUsage(calls(hcall("h1", "transfer_to_b")), 10, 2)},
		"model-b": {withUsage(calls(call("x", "nope", `{}`)), 30, 4)},
	})
	_, err := runWith(t, fake, a, "hi")
	if !errors.Is(err, ErrToolNotFound) {
		t.Fatalf("err = %v", err)
	}
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 40, OutputTokens: 6, TotalTokens: 46}) {
		t.Fatalf("usage = %+v, %v: both Agents' responses count", u, ok)
	}
}

func TestUsageFromErrorWhenTheProviderReportsNone(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	_, err := runWith(t, faketest.New(calls(call("c1", "nope", `{}`))), a, "hi")
	if u, ok := UsageFromError(err); !errors.Is(err, ErrToolNotFound) || !ok || u != (model.Usage{}) {
		t.Fatalf("err=%v usage=%+v ok=%v", err, u, ok)
	}
}

func TestUsageFromErrorInAJoin(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	_, first := runWith(t, faketest.New(withUsage(calls(call("c1", "nope", `{}`)), 7, 3)), a, "hi")
	_, second := runWith(t, faketest.New(withUsage(calls(call("c1", "nope", `{}`)), 70, 30)), a, "hi")
	if u, ok := UsageFromError(errors.Join(first, second)); !ok || u.TotalTokens != 10 {
		t.Fatalf("usage = %+v, %v: the first error in the join answers", u, ok)
	}
}

// A parallel input guardrail that trips after the model answered still leaves
// the answer's tokens counted. The guardrail waits for the response to be
// counted, so the order does not depend on the scheduler.
func TestUsageFromErrorAfterAParallelGuardrailTrips(t *testing.T) {
	answered := make(chan struct{})
	trip := inputGuard(t, "g", func(ctx context.Context, _ guardrail.InputData) (guardrail.Result, error) {
		select {
		case <-answered:
		case <-ctx.Done():
		}
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(trip))
	provider := signalProvider{Provider: faketest.New(withUsage(text("x"), 100, 5)), done: answered}
	_, err := mustRunner(t, WithProvider(provider)).Run(context.Background(), a, items.UserMessage("hi"))
	if err == nil {
		t.Fatal("tripwire did not fail the Run")
	}
	u, ok := UsageFromError(err)
	if !ok || u.TotalTokens != 105 {
		t.Errorf("usage = %+v, %v", u, ok)
	}
}

// Failures before the first model response report no usage, whatever the
// cause is.
func TestUsageFromErrorWithoutAModelResponse(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	boom := errors.New("boom")
	t.Run("provider fails", func(t *testing.T) {
		_, err := runWith(t, faketest.New(faketest.Response{Err: boom}), a, "hi")
		if u, ok := UsageFromError(err); err == nil || ok {
			t.Errorf("err=%v usage=%+v ok=%v", err, u, ok)
		}
	})
	t.Run("LLMStart hook fails", func(t *testing.T) {
		hooks := hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { return boom }}
		_, err := runWith(t, faketest.New(text("x")), a, "hi", WithRunHooks(hooks))
		if u, ok := UsageFromError(err); err == nil || ok {
			t.Errorf("err=%v usage=%+v ok=%v", err, u, ok)
		}
	})
	t.Run("second request fails", func(t *testing.T) {
		fnTool := logTool(t, &recorder{}, "nope")
		b := mustAgent(t, "b", agent.WithModel("m"), agent.WithTools(fnTool))
		fake := faketest.New(withUsage(calls(call("c1", "nope", `{"n":1}`)), 7, 3), faketest.Response{Err: boom})
		_, err := runWith(t, fake, b, "hi")
		if u, ok := UsageFromError(err); !errors.Is(err, boom) || !ok || u.TotalTokens != 10 {
			t.Errorf("err=%v usage=%+v ok=%v", err, u, ok)
		}
	})
}

// An independent Run inside a hook that runs before the parent's first model
// response does not speak for the parent.
func TestUsageFromErrorIgnoresARunInsideAHook(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	inner := mustAgent(t, "i", agent.WithModel("i"))
	hooks := hooks.Hooks{OnAgentStart: func(ctx context.Context, _ hooks.AgentStartInfo) error {
		fake := faketest.New(withUsage(calls(call("c1", "nope", `{}`)), 400, 100))
		_, err := mustRunner(t, WithProvider(fake)).Run(ctx, inner, items.UserMessage("hi"))
		return err
	}}
	_, err := runWith(t, faketest.New(text("x")), a, "hi", WithRunHooks(hooks))
	if err == nil {
		t.Fatal("hook error did not fail the Run")
	}
	if u, ok := UsageFromError(err); ok {
		t.Errorf("the inner Run's %+v was reported for a Run with no response", u)
	}
}

func pausedWithUsage(t *testing.T) (*agent.Agent, *RunState) {
	t.Helper()
	risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	r := mustRunner(t, WithProvider(faketest.New(withUsage(calls(call("c1", "risky", `{"n":1}`)), 9000, 1000))))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	return ag, ie.State
}

func TestUsageFromErrorWhenAResumeEndsEarly(t *testing.T) {
	want := model.Usage{InputTokens: 9000, OutputTokens: 1000, TotalTokens: 10000}
	r := func() *Runner { return mustRunner(t, WithProvider(faketest.New(text("done")))) }
	t.Run("streamed, consumer leaves at the first event", func(t *testing.T) {
		ag, st := pausedWithUsage(t)
		stream, err := r().ResumeStreamed(context.Background(), ag, st)
		if err != nil {
			t.Fatal(err)
		}
		for range stream.Events() {
			break
		}
		_, err = stream.Result()
		if u, ok := UsageFromError(err); !errors.Is(err, ErrStreamClosed) || !ok || u != want {
			t.Errorf("err=%v usage=%+v ok=%v", err, u, ok)
		}
	})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	t.Run("cancelled context, Resume", func(t *testing.T) {
		ag, st := pausedWithUsage(t)
		_, err := r().Resume(ctx, ag, st)
		if u, ok := UsageFromError(err); !errors.Is(err, context.Canceled) || !ok || u != want {
			t.Errorf("err=%v usage=%+v ok=%v", err, u, ok)
		}
	})
	t.Run("cancelled context, ResumeStreamed", func(t *testing.T) {
		ag, st := pausedWithUsage(t)
		stream, err := r().ResumeStreamed(ctx, ag, st)
		if err != nil {
			t.Fatal(err)
		}
		collect(stream)
		_, err = stream.Result()
		if u, ok := UsageFromError(err); !errors.Is(err, context.Canceled) || !ok || u != want {
			t.Errorf("err=%v usage=%+v ok=%v", err, u, ok)
		}
		// Nothing ran, so the state can be resumed again.
		if res, err := r().Resume(context.Background(), ag, st); err != nil || res.FinalOutput != "done" {
			t.Errorf("second resume: res=%v err=%v", res, err)
		}
	})
}

// signalProvider closes done once the first response has been returned.
type signalProvider struct {
	model.Provider
	done chan struct{}
}

func (p signalProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	resp, err := p.Provider.Generate(ctx, req)
	close(p.done)
	return resp, err
}

// An independent Run inside a Session's Load or the input filter, which fails
// before the parent's first response, does not speak for the parent.
func TestUsageFromErrorIgnoresARunInsideSessionCode(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	spend := func(ctx context.Context) error {
		inner := mustAgent(t, "i", agent.WithModel("i"))
		fake := faketest.New(withUsage(calls(call("c1", "nope", `{}`)), 400, 100))
		_, err := mustRunner(t, WithProvider(fake)).Run(ctx, inner, items.UserMessage("hi"))
		return err
	}
	t.Run("input filter", func(t *testing.T) {
		filter := WithSessionInputFilter(func(ctx context.Context, in SessionInputData) ([]items.Item, error) {
			return nil, spend(ctx)
		})
		r := mustRunner(t, WithProvider(faketest.New(text("x"))), filter)
		_, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(session.NewMemory()))
		if !errors.Is(err, ErrSessionInputFilter) {
			t.Fatalf("err = %v", err)
		}
		if u, ok := UsageFromError(err); ok {
			t.Errorf("the inner Run's %+v was reported for the parent", u)
		}
	})
	t.Run("load", func(t *testing.T) {
		r := mustRunner(t, WithProvider(faketest.New(text("x"))))
		_, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(loadFailsWith{spend}))
		if !errors.Is(err, ErrSessionLoad) {
			t.Fatalf("err = %v", err)
		}
		if u, ok := UsageFromError(err); ok {
			t.Errorf("the inner Run's %+v was reported for the parent", u)
		}
	})
}

// loadFailsWith is a Session whose Load runs fn and returns its error.
type loadFailsWith struct{ fn func(context.Context) error }

func (s loadFailsWith) Load(ctx context.Context) (session.History, error) {
	return session.History{}, s.fn(ctx)
}
func (loadFailsWith) Append(context.Context, session.Version, []items.Item) (session.Version, error) {
	return 0, errors.New("unused")
}
func (loadFailsWith) Clear(context.Context) error { return nil }
