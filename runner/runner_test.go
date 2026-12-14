package runner

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func mustRunner(t *testing.T, opts ...Option) *Runner {
	t.Helper()
	r, err := New(opts...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return r
}

// typedNilProvider exists to produce an interface holding a typed nil.
type typedNilProvider struct{}

func (*typedNilProvider) Generate(context.Context, model.Request) (model.Response, error) {
	panic("must not be called")
}

// closingProvider records whether Close was called.
type closingProvider struct {
	*faketest.Provider
	mu     sync.Mutex
	closed bool
}

func (c *closingProvider) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	return nil
}

// --- construction ---

func TestNewDefaults(t *testing.T) {
	fake := faketest.New()
	r := mustRunner(t, WithProvider(fake))
	if r.config.MaxTurns != DefaultMaxTurns || DefaultMaxTurns != 10 {
		t.Fatalf("MaxTurns = %d, want %d", r.config.MaxTurns, DefaultMaxTurns)
	}
	if fake.Calls() != 0 {
		t.Fatal("construction invoked provider")
	}
}

func TestNewMaxTurns(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New()), WithMaxTurns(3))
	if r.config.MaxTurns != 3 {
		t.Fatalf("MaxTurns = %d", r.config.MaxTurns)
	}
}

func TestNewInvalid(t *testing.T) {
	var typedNil *typedNilProvider
	var nilFake *faketest.Provider
	tests := []struct {
		name string
		opts []Option
	}{
		{"no options", nil},
		{"nil provider", []Option{WithProvider(nil)}},
		{"typed nil provider", []Option{WithProvider(typedNil)}},
		{"typed nil fake", []Option{WithProvider(nilFake)}},
		{"zero max turns", []Option{WithProvider(faketest.New()), WithMaxTurns(0)}},
		{"negative max turns", []Option{WithProvider(faketest.New()), WithMaxTurns(-1)}},
		{"nil option", []Option{WithProvider(faketest.New()), nil}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := New(tt.opts...)
			if !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("err = %v, want ErrInvalidConfig", err)
			}
			if r != nil {
				t.Fatal("non-nil Runner returned with error")
			}
		})
	}
}

// --- Run validation ---

func TestRunInvalidInputs(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("x")})
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	ctx := context.Background()

	if _, err := r.Run(ctx, nil, items.UserMessage("hi")); !errors.Is(err, agent.ErrInvalid) {
		t.Errorf("nil agent: err = %v", err)
	}
	if _, err := r.Run(ctx, &agent.Agent{}, items.UserMessage("hi")); !errors.Is(err, agent.ErrInvalid) {
		t.Errorf("zero agent: err = %v", err)
	}
	var nilRunner *Runner
	if _, err := nilRunner.Run(ctx, a, items.UserMessage("hi")); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil runner: err = %v", err)
	}
	if _, err := (&Runner{}).Run(ctx, a, items.UserMessage("hi")); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("zero runner: err = %v", err)
	}
	//lint:ignore SA1012 a nil context is the case under test
	if _, err := r.Run(nil, a, items.UserMessage("hi")); !errors.Is(err, ErrInvalidConfig) { //nolint:staticcheck // nil context under test
		t.Errorf("nil context: err = %v, want ErrInvalidConfig", err)
	}
	if fake.Calls() != 0 {
		t.Fatalf("provider called %d times for invalid input", fake.Calls())
	}
}

// --- success path and request construction ---

func TestRunSuccess(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("hello back")})
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithID("id-1"), agent.WithModel("model-x"), agent.WithInstructions("be nice"))

	res, err := r.Run(context.Background(), a, items.UserMessage("hello"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalItem == nil || !faketest.SameItem(*res.FinalItem, items.Item{Kind: items.ItemAssistant, Text: "hello back"}) {
		t.Fatalf("final item = %+v", res.FinalItem)
	}
	requireTextResult(t, res, "hello back", a, 1)

	reqs := fake.Requests()
	if len(reqs) != 1 {
		t.Fatalf("calls = %d", len(reqs))
	}
	req := reqs[0]
	if req.Model != "model-x" || req.Instructions != "be nice" {
		t.Fatalf("request = %+v", req)
	}
	if len(req.Items) != 1 || !faketest.SameItem(req.Items[0], items.Item{Kind: items.ItemUser, Text: "hello"}) {
		t.Fatalf("items = %+v, want exactly one user item", req.Items)
	}
}

func TestRunEmptyTextOutputSucceeds(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("")})))
	res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage(""))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "" || res.Turns != 1 {
		t.Fatalf("result = %+v", res)
	}
}

func TestRunSingleTurnAppendsAssistantItem(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("out")})))
	s := r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "in")
	step, err := r.runSingleTurn(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if step.kind != stepCompleted || step.output != "out" || step.calls != nil {
		t.Fatalf("step = %+v", step)
	}
	want := []items.Item{{Kind: items.ItemUser, Text: "in"}, {Kind: items.ItemAssistant, Text: "out"}}
	if len(s.items) != 2 || !faketest.SameItem(s.items[0], want[0]) || !faketest.SameItem(s.items[1], want[1]) {
		t.Fatalf("items = %+v", s.items)
	}
	if s.turn != 1 {
		t.Fatalf("runSingleTurn did not charge provider call: %d", s.turn)
	}
}

func TestRunProviderMutationDoesNotAffectState(t *testing.T) {
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		req.Items[0].Text = "mutated"
		_ = append(req.Items, items.Item{Kind: items.ItemUser, Text: "extra"})
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(fake))
	s := r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "orig")
	if _, err := r.runSingleTurn(context.Background(), s); err != nil {
		t.Fatal(err)
	}
	if s.items[0].Text != "orig" || len(s.items) != 2 {
		t.Fatalf("state corrupted by provider: %+v", s.items)
	}
}

// --- invalid/unsupported responses never complete ---

func TestRunRejectsInvalidResponses(t *testing.T) {
	tests := []struct {
		name string
		resp model.Response
		want error
	}{
		{"no outputs", model.Response{}, model.ErrInvalidResponse},
		{"text without value", model.Response{Output: []model.Output{{Kind: model.OutputText}}}, model.ErrInvalidResponse},
		{"missing kind", model.Response{Output: []model.Output{{}}}, model.ErrInvalidResponse},
		{"tool call", model.Response{Output: []model.Output{{Kind: "tool_call"}}}, model.ErrUnsupportedAction},
		{"text and tool call", model.Response{Output: []model.Output{
			{Kind: model.OutputText, Text: strPtr("partial")}, {Kind: "tool_call"},
		}}, model.ErrUnsupportedAction},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fake := faketest.New(faketest.Response{Response: tt.resp})
			r := mustRunner(t, WithProvider(fake), WithMaxTurns(5))
			res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
			if res != nil {
				t.Fatalf("completed result returned: %+v", res)
			}
			if fake.Calls() != 1 {
				t.Fatalf("calls = %d, want exactly 1 (no retry, no continue)", fake.Calls())
			}
		})
	}
}

func TestRunErrorsDoNotLeakInputs(t *testing.T) {
	const secretIn, secretSys, secretOut = "SECRET-INPUT", "SECRET-SYS", "SECRET-OUT"
	cases := []faketest.Response{
		{Response: model.Response{Output: []model.Output{{Kind: model.OutputText, Text: strPtr(secretOut)}, {Kind: "tool_call"}}}},
		{Response: model.Response{Output: []model.Output{{Kind: model.OutputText, Text: strPtr(secretOut)}, {Kind: model.OutputText, Text: strPtr(secretOut)}}}},
		{Response: model.Response{Output: []model.Output{{Kind: model.OutputText, Text: strPtr(secretOut), Payload: []byte(`"` + secretOut + `"`)}}}},
	}
	for i, c := range cases {
		r := mustRunner(t, WithProvider(faketest.New(c)))
		_, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m"), agent.WithInstructions(secretSys)), items.UserMessage(secretIn))
		if err == nil {
			t.Fatalf("case %d: expected error", i)
		}
		for _, s := range []string{secretIn, secretSys, secretOut} {
			if strings.Contains(err.Error(), s) {
				t.Fatalf("case %d: error %q leaks %q", i, err, s)
			}
		}
	}
}

// --- provider errors ---

type providerError struct{ Code int }

func (e *providerError) Error() string { return fmt.Sprintf("provider error %d", e.Code) }

func TestRunPreservesProviderErrors(t *testing.T) {
	sentinel := errors.New("rate limited")
	typed := &providerError{Code: 429}
	for _, perr := range []error{sentinel, typed, fmt.Errorf("wrapped: %w", typed)} {
		r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Err: perr})))
		res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
		if res != nil {
			t.Fatal("result returned with provider error")
		}
		if !errors.Is(err, perr) {
			t.Fatalf("errors.Is lost provider error: %v", err)
		}
		if perr != sentinel {
			var pe *providerError
			if !errors.As(err, &pe) || pe.Code != 429 {
				t.Fatalf("errors.As lost provider error: %v", err)
			}
		}
	}
}

// --- cancellation ---

func TestRunAlreadyCancelled(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("x")})
	r := mustRunner(t, WithProvider(fake))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if fake.Calls() != 0 {
		t.Fatal("provider invoked with cancelled context")
	}
}

func TestRunCancelledDuringProvider(t *testing.T) {
	started := make(chan struct{})
	fake := faketest.New(faketest.Response{WaitForCancel: true, Started: started})
	r := mustRunner(t, WithProvider(fake))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		<-started
		cancel()
	}()
	res, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
}

func TestRunDeadlineExceeded(t *testing.T) {
	var gotDeadline bool
	fake := faketest.NewFunc(func(ctx context.Context, _ model.Request) (model.Response, error) {
		_, gotDeadline = ctx.Deadline()
		<-ctx.Done()
		return model.Response{}, ctx.Err()
	})
	r := mustRunner(t, WithProvider(fake))
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	res, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, context.DeadlineExceeded) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if !gotDeadline {
		t.Fatal("deadline not propagated to provider")
	}
}

func TestRunCancelledAfterProviderReturns(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("too late"), BeforeReturn: cancel})
	r := mustRunner(t, WithProvider(fake))
	res, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || res != nil {
		t.Fatalf("res = %v, err = %v; want cancellation to win over valid response", res, err)
	}
}

// --- concurrency and isolation ---

func echoProvider() *faketest.Provider {
	return faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		if len(req.Items) != 1 {
			return model.Response{}, fmt.Errorf("leaked history: %d items", len(req.Items))
		}
		in := req.Items[0].Text
		if strings.HasPrefix(in, "fail") {
			return model.Response{}, errors.New("boom")
		}
		return faketest.TextResponse("echo:" + in), nil
	})
}

func TestRunConcurrentSharedRunnerAndAgent(t *testing.T) {
	fake := echoProvider()
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))

	const n = 64
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in := fmt.Sprintf("in-%d", i)
			if i%3 == 0 {
				in = fmt.Sprintf("fail-%d", i)
			}
			res, err := r.Run(context.Background(), a, items.UserMessage(in))
			if i%3 == 0 {
				if err == nil || res != nil {
					t.Errorf("run %d: expected failure, got %v, %v", i, res, err)
				}
				return
			}
			if err != nil {
				t.Errorf("run %d: %v", i, err)
				return
			}
			if res.FinalOutput != "echo:"+in || res.Turns != 1 || res.AgentID != a.ID() {
				t.Errorf("run %d: result %+v", i, res)
			}
		}()
	}
	wg.Wait()
	if fake.Calls() != n {
		t.Fatalf("calls = %d, want %d", fake.Calls(), n)
	}
}

func TestRunIndependentSequentialExecutions(t *testing.T) {
	fake := echoProvider()
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	for _, in := range []string{"one", "fail", "two"} {
		res, err := r.Run(context.Background(), a, items.UserMessage(in))
		if in == "fail" {
			if err == nil {
				t.Fatal("expected error")
			}
			continue
		}
		if err != nil || res.FinalOutput != "echo:"+in || res.Turns != 1 {
			t.Fatalf("run %q: %+v, %v", in, res, err)
		}
	}
	for i, req := range fake.Requests() {
		if len(req.Items) != 1 {
			t.Fatalf("request %d carried history from another run: %+v", i, req.Items)
		}
	}
}

// TestRunDoesNotStartGoroutines inspects all goroutine stacks while the
// provider is executing, so it is independent of unrelated goroutines
// starting or exiting elsewhere in the process.
func TestRunDoesNotStartGoroutines(t *testing.T) {
	var stacks string
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(fake))
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}

	inRun := 0
	for _, g := range strings.Split(stacks, "\n\n") {
		if strings.Contains(g, faketest.RunnerPkg+"(*Runner).Run(") {
			inRun++
		}
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
	if inRun != 1 {
		t.Fatalf("Run appears on %d goroutine stacks, want exactly 1 (the caller's)", inRun)
	}
}

func TestRunDoesNotCloseInjectedProvider(t *testing.T) {
	p := &closingProvider{Provider: faketest.New(
		faketest.Response{Response: faketest.TextResponse("a")},
		faketest.Response{Err: errors.New("x")},
	)}
	r := mustRunner(t, WithProvider(p))
	a := mustAgent(t, "a", agent.WithModel("m"))
	_, _ = r.Run(context.Background(), a, items.UserMessage("1"))
	_, _ = r.Run(context.Background(), a, items.UserMessage("2"))
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		t.Fatal("Runner closed an application-owned provider")
	}
}

func TestRunStateInitialization(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	s1 := newRunState(a, "x")
	s2 := newRunState(a, "y")
	if s1.current != a || s1.turn != 0 || len(s1.items) != 1 || !faketest.SameItem(s1.items[0], items.Item{Kind: items.ItemUser, Text: "x"}) {
		t.Fatalf("initial state = %+v", s1)
	}
	if err := s1.appendItem(items.Item{Kind: items.ItemAssistant, Text: "r"}); err != nil {
		t.Fatal(err)
	}
	if len(s2.items) != 1 || s2.items[0].Text != "y" {
		t.Fatalf("states not isolated: %+v", s2.items)
	}
}

func strPtr(s string) *string { return &s }
