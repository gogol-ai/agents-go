package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/internal/leakcheck"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// concWait bounds every wait of a concurrency test, so that a broken
// implementation fails instead of hanging.
const concWait = 5 * time.Second

// awaitSignal waits for ch to be closed (or to deliver) or for ctx to end.
func awaitSignal(ctx context.Context, ch <-chan struct{}) error {
	select {
	case <-ch:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(concWait):
		return errors.New("timed out waiting for a signal")
	}
}

// concTool builds a function tool with an open object schema.
func concTool[Out any](t *testing.T, name string, fn func(ctx context.Context) (Out, error)) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (Out, error) { return fn(ctx) })
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

// toolResults returns the tool results of req as "callID=output" (with
// "!error" appended for error results), in request order.
func toolResults(req model.Request) []string {
	var out []string
	for _, it := range req.Items {
		if it.Kind != items.ItemToolResult {
			continue
		}
		s := it.ToolResult.CallID + "=" + it.ToolResult.Output
		if it.ToolResult.IsError {
			s += "!error"
		}
		out = append(out, s)
	}
	return out
}

// goroutineID returns the calling goroutine's ID as printed in stacks.
func goroutineID() string {
	buf := make([]byte, 64)
	return strings.Fields(string(buf[:runtime.Stack(buf, false)]))[1]
}

func allStacks() string {
	buf := make([]byte, 1<<20)
	return string(buf[:runtime.Stack(buf, true)])
}

// --- 1.1 configuration ---

func TestWithToolConcurrencyOption(t *testing.T) {
	fake := faketest.New()
	if r := mustRunner(t, WithProvider(fake)); r.toolConcurrency != 1 {
		t.Fatalf("default = %d", r.toolConcurrency)
	}
	for _, n := range []int{1, 4, 100} {
		if r := mustRunner(t, WithProvider(fake), WithToolConcurrency(n)); r.toolConcurrency != n {
			t.Errorf("WithToolConcurrency(%d) stored %d", n, r.toolConcurrency)
		}
	}
	for _, n := range []int{0, -1} {
		if _, err := New(WithProvider(fake), WithToolConcurrency(n)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("WithToolConcurrency(%d): err = %v", n, err)
		}
	}
}

func TestDefaultToolConcurrencyIsSequential(t *testing.T) {
	var (
		order  []string
		stacks []string
	)
	fnTool := func(name string) *tool.Function {
		return concTool(t, name, func(context.Context) (string, error) {
			order = append(order, name) // unsynchronized: -race proves no overlap
			stacks = append(stacks, allStacks())
			return name, nil
		})
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool("x"), fnTool("y")))
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)), text("done"))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(order, []string{"x", "y"}) {
		t.Fatalf("order = %v", order)
	}
	for _, s := range stacks {
		faketest.AssertNoSDKGoroutines(t, s)
	}
}

// --- 2.1 concurrent path ---

func TestConcurrentHandlersOverlap(t *testing.T) {
	started := map[string]chan struct{}{"x": make(chan struct{}), "y": make(chan struct{})}
	fnTool := func(name, other string) *tool.Function {
		return concTool(t, name, func(ctx context.Context) (string, error) {
			close(started[name])
			if err := awaitSignal(ctx, started[other]); err != nil {
				return "", err
			}
			return name, nil
		})
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool("x", "y"), fnTool("y", "x")))
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)), text("done"))
	res, err := mustRunner(t, WithProvider(fake), WithToolConcurrency(2)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done" {
		t.Fatalf("output = %q", res.FinalOutput)
	}
	if got := toolResults(fake.Requests()[1]); !slices.Equal(got, []string{`1="x"`, `2="y"`}) {
		t.Fatalf("results = %v", got)
	}
	assertNoLeftoverGoroutines(t)
}

func TestToolConcurrencyLimitBoundsOverlap(t *testing.T) {
	var (
		running, maxRunning, startedN atomic.Int32
		maxGoroutines                 atomic.Int32
		bothStarted, firstChecked     = make(chan struct{}), make(chan struct{})
		tooEarly                      atomic.Bool
	)
	fnTool := concTool(t, "t", func(ctx context.Context) (int, error) {
		n := running.Add(1)
		defer running.Add(-1)
		for {
			m := maxRunning.Load()
			if n <= m || maxRunning.CompareAndSwap(m, n) {
				break
			}
		}
		if g := int32(len(leakcheck.Goroutines())); g > maxGoroutines.Load() {
			maxGoroutines.Store(g)
		}
		switch startedN.Add(1) {
		case 1:
			if err := awaitSignal(ctx, bothStarted); err != nil {
				return 0, err
			}
			// The first two calls are both still running, so no later call
			// may have started.
			if startedN.Load() > 2 {
				tooEarly.Store(true)
			}
			close(firstChecked)
		case 2:
			close(bothStarted)
			if err := awaitSignal(ctx, firstChecked); err != nil {
				return 0, err
			}
		}
		return 0, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool))
	batch := make([]items.FunctionCall, 5)
	for i := range batch {
		batch[i] = call(fmt.Sprint(i), "t", fmt.Sprintf(`{"i":%d}`, i))
	}
	fake := faketest.New(calls(batch...), text("done"))
	if _, err := mustRunner(t, WithProvider(fake), WithToolConcurrency(2)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if startedN.Load() != 5 || maxRunning.Load() != 2 || tooEarly.Load() {
		t.Fatalf("started %d, max running %d, too early %v", startedN.Load(), maxRunning.Load(), tooEarly.Load())
	}
	if g := maxGoroutines.Load(); g < 1 || g > 2 {
		t.Fatalf("SDK goroutines during the batch: %d, want 1..2", g)
	}
	assertNoLeftoverGoroutines(t)
}

func TestSingleCallStartsNoGoroutine(t *testing.T) {
	var stacks, handlerG string
	fnTool := concTool(t, "t", func(context.Context) (int, error) {
		stacks, handlerG = allStacks(), goroutineID()
		return 1, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(calls(call("1", "t", `{}`)), text("done"))
	if _, err := mustRunner(t, WithProvider(fake), WithToolConcurrency(4)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
	if handlerG != goroutineID() {
		t.Fatalf("handler ran on goroutine %s, Run on %s", handlerG, goroutineID())
	}
}

func TestAgentToolOnlyBatchStartsNoGoroutine(t *testing.T) {
	var stacks []string
	c1 := mustAgent(t, "C1", agent.WithModel("c1"))
	c2 := mustAgent(t, "C2", agent.WithModel("c2"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithAgentTools(
		mustAgentTool(t, c1, agent.WithAgentToolName("one")), mustAgentTool(t, c2, agent.WithAgentToolName("two"))))
	parentCalls := 0
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model != "m" {
			stacks = append(stacks, allStacks())
			return faketest.TextResponse(req.Model), nil
		}
		parentCalls++
		if parentCalls == 1 {
			return faketest.CallsResponse(atcall("1", "one", "a"), atcall("2", "two", "b")), nil
		}
		return faketest.TextResponse("done"), nil
	})
	if _, err := mustRunner(t, WithProvider(fake), WithToolConcurrency(4), WithMaxTotalTurns(10)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if len(stacks) != 2 {
		t.Fatalf("nested model calls = %d", len(stacks))
	}
	for _, s := range stacks {
		faketest.AssertNoSDKGoroutines(t, s)
	}
}

func TestMixedBatchRunsAgentToolsInOrderDuringHandlers(t *testing.T) {
	var (
		started = make(chan struct{}, 2)
		release = make(chan struct{})
		nested  []string
		runG    = goroutineID()
	)
	fn := func(name string) *tool.Function {
		return concTool(t, name, func(ctx context.Context) (string, error) {
			started <- struct{}{}
			if err := awaitSignal(ctx, release); err != nil {
				return "", err
			}
			return name, nil
		})
	}
	c1 := mustAgent(t, "C1", agent.WithModel("c1"))
	c2 := mustAgent(t, "C2", agent.WithModel("c2"))
	a := mustAgent(t, "A", agent.WithModel("m"),
		agent.WithTools(fn("f1"), fn("f2")),
		agent.WithAgentTools(mustAgentTool(t, c1, agent.WithAgentToolName("one")), mustAgentTool(t, c2, agent.WithAgentToolName("two"))))
	parentCalls := 0
	fake := faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		switch req.Model {
		case "c1":
			// Both handlers are running, and still blocked, during the first
			// nested execution.
			for range 2 {
				if err := awaitSignal(ctx, started); err != nil {
					return model.Response{}, err
				}
			}
		case "c2":
			close(release)
		default:
			parentCalls++
			if parentCalls == 1 {
				return faketest.CallsResponse(call("1", "f1", `{}`), atcall("2", "one", "a"),
					call("3", "f2", `{}`), atcall("4", "two", "b")), nil
			}
			return faketest.TextResponse("done"), nil
		}
		if goroutineID() != runG {
			return model.Response{}, errors.New("nested execution left the Run's goroutine")
		}
		nested = append(nested, req.Model)
		return faketest.TextResponse(req.Model), nil
	})
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(4), WithMaxTotalTurns(10))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(nested, []string{"c1", "c2"}) {
		t.Fatalf("nested order = %v", nested)
	}
	reqs := requestsFor(fake, "m")
	want := []string{`1="f1"`, `2="c1"`, `3="f2"`, `4="c2"`}
	if got := toolResults(reqs[len(reqs)-1]); !slices.Equal(got, want) {
		t.Fatalf("results = %v, want %v", got, want)
	}
	assertNoLeftoverGoroutines(t)
}

func TestConcurrentBatchValidatedBeforeAnyHandler(t *testing.T) {
	var ran atomic.Int32
	fnTool, err := tool.FunctionOf("t", "d",
		json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}`),
		func(context.Context, map[string]any) (int, error) { ran.Add(1); return 0, nil })
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(calls(call("1", "t", `{"n":1}`), call("2", "t", `{"n":"x"}`)))
	_, err = mustRunner(t, WithProvider(fake), WithToolConcurrency(4)).Run(context.Background(), a, items.UserMessage("hi"))
	var ae *tool.ArgumentsError
	if !errors.As(err, &ae) || ran.Load() != 0 {
		t.Fatalf("err = %v, handlers ran %d", err, ran.Load())
	}
	assertNoLeftoverGoroutines(t)
}

// --- 2.2 order of hooks, history, and events ---

// reverseOrderAgent has tools x and y; y finishes before x returns.
func reverseOrderAgent(t *testing.T) *agent.Agent {
	t.Helper()
	yDone := make(chan struct{})
	x := concTool(t, "x", func(ctx context.Context) (string, error) {
		if err := awaitSignal(ctx, yDone); err != nil {
			return "", err
		}
		return "x", nil
	})
	y := concTool(t, "y", func(context.Context) (string, error) {
		defer close(yDone)
		return "y", nil
	})
	return mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(x, y))
}

func TestConcurrentBatchRecordsInCallOrder(t *testing.T) {
	var (
		seq  []string
		runG = goroutineID()
	)
	hk := hooks.Hooks{
		OnToolStart: func(_ context.Context, info hooks.ToolStartInfo) error {
			seq = append(seq, "start:"+info.Call.Name+":"+goroutineID())
			return nil
		},
		OnToolEnd: func(_ context.Context, info hooks.ToolEndInfo) error {
			seq = append(seq, "end:"+info.Call.Name+":"+goroutineID())
			return nil
		},
	}
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)), text("done"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithRunHooks(hk))
	if _, err := r.Run(context.Background(), reverseOrderAgent(t), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	want := []string{"start:x:" + runG, "start:y:" + runG, "end:x:" + runG, "end:y:" + runG}
	if !slices.Equal(seq, want) {
		t.Fatalf("hooks = %v, want %v", seq, want)
	}
	if got := toolResults(fake.Requests()[1]); !slices.Equal(got, []string{`1="x"`, `2="y"`}) {
		t.Fatalf("results = %v", got)
	}
	assertNoLeftoverGoroutines(t)
}

func TestConcurrentBatchStreamsOutputsInCallOrder(t *testing.T) {
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)), text("done"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2))
	evs := collect(mustStream(t, r, reverseOrderAgent(t), "hi"))
	assertOrder(t, evs,
		"agent:A",
		"item:tool_called:1:function", "item:tool_called:2:function",
		"item:tool_output:1:function", "item:tool_output:2:function",
		"item:message_output_created:done", "finished:done")
	assertNoLeftoverGoroutines(t)
}

// --- 2.3 panics outside the handler ---

type panickyOutput struct{}

func (panickyOutput) MarshalJSON() ([]byte, error) { panic("encoder exploded") }

func panicAgent(t *testing.T) *agent.Agent {
	t.Helper()
	p := concTool(t, "p", func(context.Context) (panickyOutput, error) { return panickyOutput{}, nil })
	ok := concTool(t, "ok", func(context.Context) (string, error) { return "fine", nil })
	return mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(p, ok))
}

func TestConcurrentPanicOutsideHandlerAsResult(t *testing.T) {
	fake := faketest.New(calls(call("1", "p", `{}`), call("2", "ok", `{}`)), text("done"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	res, err := r.Run(context.Background(), panicAgent(t), items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "done" {
		t.Fatalf("res %v, err %v", res, err)
	}
	want := []string{"1=" + toolErrorOutput + "!error", `2="fine"`}
	if got := toolResults(fake.Requests()[1]); !slices.Equal(got, want) {
		t.Fatalf("results = %v, want %v", got, want)
	}
	assertNoLeftoverGoroutines(t)
}

func TestConcurrentPanicOutsideHandlerAborts(t *testing.T) {
	fake := faketest.New(calls(call("1", "p", `{}`), call("2", "ok", `{}`)), text("never"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2))
	_, err := r.Run(context.Background(), panicAgent(t), items.UserMessage("hi"))
	if !errors.Is(err, tool.ErrExecution) || !strings.Contains(err.Error(), "encoder exploded") || fake.Calls() != 1 {
		t.Fatalf("err = %v, calls %d", err, fake.Calls())
	}
	assertNoLeftoverGoroutines(t)
}

// --- 3.1 first failure ---

// failingPair has tool "bad", which fails with boom once "waiter" has
// started, and "waiter", which blocks until its context is done and reports
// whether it saw the cancellation. With asResult the waiter returns as soon
// as bad has failed instead.
type failingPair struct {
	agent        *agent.Agent
	boom         error
	sawCancel    atomic.Bool
	waiterCalled atomic.Bool
}

func newFailingPair(t *testing.T, waitForCancel bool) *failingPair {
	t.Helper()
	p := &failingPair{boom: errors.New("boom")}
	started, failed := make(chan struct{}), make(chan struct{})
	bad := concTool(t, "bad", func(ctx context.Context) (string, error) {
		defer close(failed)
		if err := awaitSignal(ctx, started); err != nil {
			return "", err
		}
		return "", p.boom
	})
	waiter := concTool(t, "waiter", func(ctx context.Context) (string, error) {
		p.waiterCalled.Store(true)
		close(started)
		if !waitForCancel {
			if err := awaitSignal(ctx, failed); err != nil {
				return "", err
			}
			return "kept", nil
		}
		select {
		case <-ctx.Done():
			p.sawCancel.Store(true)
			return "", ctx.Err()
		case <-time.After(concWait):
			return "", errors.New("context was never cancelled")
		}
	})
	p.agent = mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(bad, waiter))
	return p
}

func TestConcurrentAbortCancelsOtherCalls(t *testing.T) {
	p := newFailingPair(t, true)
	var starts, ends int
	hk := hooks.Hooks{
		OnToolStart: func(context.Context, hooks.ToolStartInfo) error { starts++; return nil },
		OnToolEnd:   func(context.Context, hooks.ToolEndInfo) error { ends++; return nil },
	}
	fake := faketest.New(calls(call("1", "bad", `{}`), call("2", "waiter", `{}`)), text("never"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithRunHooks(hk))
	state := r.newRootState(p.agent, "hi")
	_, err := r.run(context.Background(), state)
	if !errors.Is(err, tool.ErrExecution) || !errors.Is(err, p.boom) || !strings.Contains(err.Error(), `tool "bad" (call "1")`) {
		t.Fatalf("err = %v", err)
	}
	if !p.sawCancel.Load() {
		t.Fatal("waiting handler did not see its context cancelled")
	}
	if starts != 2 || ends != 0 || fake.Calls() != 1 {
		t.Fatalf("starts %d, ends %d, model calls %d", starts, ends, fake.Calls())
	}
	for _, it := range state.items {
		if it.Kind == items.ItemToolResult {
			t.Fatalf("result recorded for a failed batch: %+v", it.ToolResult)
		}
	}
	assertNoLeftoverGoroutines(t)
}

func TestConcurrentFailureAsResultKeepsOtherResult(t *testing.T) {
	p := newFailingPair(t, false)
	var ends []string
	hk := hooks.Hooks{OnToolEnd: func(_ context.Context, info hooks.ToolEndInfo) error {
		ends = append(ends, fmt.Sprintf("%s:%v", info.Call.Name, info.Result.IsError))
		return nil
	}}
	fake := faketest.New(calls(call("1", "bad", `{}`), call("2", "waiter", `{}`)), text("done"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2),
		WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}), WithRunHooks(hk))
	if _, err := r.Run(context.Background(), p.agent, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	want := []string{"1=" + toolErrorOutput + "!error", `2="kept"`}
	if got := toolResults(fake.Requests()[1]); !slices.Equal(got, want) {
		t.Fatalf("results = %v, want %v", got, want)
	}
	if !slices.Equal(ends, []string{"bad:true", "waiter:false"}) {
		t.Fatalf("end hooks = %v", ends)
	}
	assertNoLeftoverGoroutines(t)
}

func TestConcurrentToolStartErrorRunsNoHandler(t *testing.T) {
	var ran atomic.Int32
	fnTool := concTool(t, "t", func(context.Context) (int, error) { ran.Add(1); return 0, nil })
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool))
	hookErr := errors.New("hook says no")
	var starts int
	hk := hooks.Hooks{OnToolStart: func(context.Context, hooks.ToolStartInfo) error { starts++; return hookErr }}
	fake := faketest.New(calls(call("1", "t", `{}`), call("2", "t", `{"k":1}`)), text("never"))
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithRunHooks(hk))
	_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, hooks.ErrFailed) || !errors.Is(err, hookErr) {
		t.Fatalf("err = %v", err)
	}
	if starts != 1 || ran.Load() != 0 {
		t.Fatalf("start hooks %d, handlers ran %d", starts, ran.Load())
	}
	assertNoLeftoverGoroutines(t)
}

func TestConcurrentNestedBudgetFailureCancelsHandlers(t *testing.T) {
	var sawCancel atomic.Bool
	started := make(chan struct{})
	waiter := concTool(t, "waiter", func(ctx context.Context) (string, error) {
		close(started)
		select {
		case <-ctx.Done():
			sawCancel.Store(true)
			return "", ctx.Err()
		case <-time.After(concWait):
			return "", errors.New("context was never cancelled")
		}
	})
	child := mustAgent(t, "Child", agent.WithModel("c"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(waiter),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("child"))))
	// The nested execution starts only once the handler is running.
	hk := hooks.Hooks{OnToolStart: func(ctx context.Context, info hooks.ToolStartInfo) error {
		if info.ToolType == tool.TypeAgent {
			return awaitSignal(ctx, started)
		}
		return nil
	}}
	// Both policies: a shared limit is fatal under either.
	for _, policy := range []ToolErrorAction{AbortExecution, ReturnErrorToModel} {
		started = make(chan struct{})
		sawCancel.Store(false)
		fake := faketest.New(calls(call("1", "waiter", `{}`), atcall("2", "child", "go")), text("never"))
		r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithMaxTotalTurns(1),
			WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}), WithRunHooks(hk))
		_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
		if !errors.Is(err, ErrTotalTurnsExceeded) {
			t.Fatalf("policy %d: err = %v", policy, err)
		}
		if !sawCancel.Load() || fake.Calls() != 1 {
			t.Fatalf("policy %d: saw cancel %v, model calls %d", policy, sawCancel.Load(), fake.Calls())
		}
		assertNoLeftoverGoroutines(t)
	}
}

// --- 3.2 Run-context cancellation ---

func TestRunCancelledDuringConcurrentBatch(t *testing.T) {
	var startedN atomic.Int32
	started := make(chan struct{}, 3)
	// The handlers fail on cancellation; under ReturnErrorToModel that
	// would be a result, and cancellation must still win.
	fnTool := concTool(t, "w", func(ctx context.Context) (string, error) {
		startedN.Add(1)
		started <- struct{}{}
		select {
		case <-ctx.Done():
			return "", errors.New("handler failed after cancellation")
		case <-time.After(concWait):
			return "", errors.New("context was never cancelled")
		}
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool))
	for _, policy := range []ToolErrorAction{AbortExecution, ReturnErrorToModel} {
		startedN.Store(0)
		var ends int
		hk := hooks.Hooks{OnToolEnd: func(context.Context, hooks.ToolEndInfo) error { ends++; return nil }}
		fake := faketest.New(
			calls(call("1", "w", `{}`), call("2", "w", `{"k":2}`), call("3", "w", `{"k":3}`)), text("never"))
		r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2),
			WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}), WithRunHooks(hk))
		ctx, cancel := context.WithCancel(context.Background())
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-started
			<-started
			cancel()
		}()
		state := r.newRootState(a, "hi")
		_, err := r.run(ctx, state)
		wg.Wait()
		cancel()
		if !errors.Is(err, context.Canceled) || errors.Is(err, tool.ErrExecution) {
			t.Fatalf("policy %d: err = %v", policy, err)
		}
		if startedN.Load() != 2 {
			t.Fatalf("policy %d: %d handlers started, want 2 (the queued call must not start)", policy, startedN.Load())
		}
		if ends != 0 || fake.Calls() != 1 {
			t.Fatalf("policy %d: end hooks %d, model calls %d", policy, ends, fake.Calls())
		}
		for _, it := range state.items {
			if it.Kind == items.ItemToolResult {
				t.Fatalf("policy %d: result recorded for a cancelled batch", policy)
			}
		}
		assertNoLeftoverGoroutines(t)
	}
}

// --- 3.3 joining ---

// Nested executions deliver no stream events, so a consumer can stop only
// between batches or while a batch's results are delivered. Stopping at the
// first tool output of a mixed concurrent batch must deliver nothing more
// and leave no goroutine behind.
func TestStreamConsumerStopsDuringConcurrentBatchResults(t *testing.T) {
	var handlers atomic.Int32
	fn := func(name string) *tool.Function {
		return concTool(t, name, func(context.Context) (string, error) { handlers.Add(1); return name, nil })
	}
	child := mustAgent(t, "Child", agent.WithModel("c"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fn("f1"), fn("f2")),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("child"))))
	parentCalls := 0
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model == "c" {
			return faketest.TextResponse("nested"), nil
		}
		parentCalls++
		if parentCalls == 1 {
			return faketest.CallsResponse(call("1", "f1", `{}`), atcall("2", "child", "go"), call("3", "f2", `{}`)), nil
		}
		return faketest.TextResponse("never"), nil
	})
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(4), WithMaxTotalTurns(10))
	s := mustStream(t, r, a, "hi")
	var evs []StreamEvent
	for ev := range s.Events() {
		evs = append(evs, ev)
		if ie, ok := ev.(ItemEvent); ok && ie.Name == ItemEventToolOutput {
			break
		}
	}
	assertNoLeftoverGoroutines(t)
	if _, err := s.Result(); !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("result err = %v", err)
	}
	if got := describe(evs); got[len(got)-1] != "item:tool_output:1:function" {
		t.Fatalf("events = %v", got)
	}
	if handlers.Load() != 2 || parentCalls != 1 {
		t.Fatalf("handlers %d, parent model calls %d", handlers.Load(), parentCalls)
	}
}

// A nested execution may run its own concurrent batch; its pool is joined
// before the nested execution returns.
func TestNestedExecutionRunsItsOwnConcurrentBatch(t *testing.T) {
	started := map[string]chan struct{}{"x": make(chan struct{}), "y": make(chan struct{})}
	fnTool := func(name, other string) *tool.Function {
		return concTool(t, name, func(ctx context.Context) (string, error) {
			close(started[name])
			if err := awaitSignal(ctx, started[other]); err != nil {
				return "", err
			}
			return name, nil
		})
	}
	child := mustAgent(t, "Child", agent.WithModel("c"), agent.WithTools(fnTool("x", "y"), fnTool("y", "x")))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("child"))))
	var afterNestedBatch []string
	n := map[string]int{}
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		n[req.Model]++
		switch {
		case req.Model == "m" && n["m"] == 1:
			return faketest.CallsResponse(atcall("1", "child", "go")), nil
		case req.Model == "c" && n["c"] == 1:
			return faketest.CallsResponse(call("a", "x", `{}`), call("b", "y", `{}`)), nil
		case req.Model == "c":
			afterNestedBatch = leakcheck.Goroutines()
			return faketest.TextResponse("nested done"), nil
		}
		return faketest.TextResponse("done"), nil
	})
	r := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithMaxTotalTurns(10))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if len(afterNestedBatch) != 0 {
		t.Fatalf("goroutines left after the nested batch:\n%s", strings.Join(afterNestedBatch, "\n\n"))
	}
	assertNoLeftoverGoroutines(t)
}
