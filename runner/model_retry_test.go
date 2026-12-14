package runner

import (
	"context"
	"errors"
	"runtime"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/model"
)

// transientErr is a provider error that reports whether it is retryable and
// may request a delay.
type transientErr struct {
	retry bool
	after time.Duration
}

func (e transientErr) Error() string   { return "transient" }
func (e transientErr) Retryable() bool { return e.retry }
func (e transientErr) RetryAfter() (time.Duration, bool) {
	return e.after, e.after > 0
}

var (
	errRetryable = transientErr{retry: true}
	errPermanent = transientErr{retry: false}
)

// recordSleeps replaces retrySleep and the jitter for the test, recording
// the waits; jitter is always the maximum, so a wait equals its cap.
func recordSleeps(t *testing.T) *[]time.Duration {
	t.Helper()
	var waits []time.Duration
	oldSleep, oldJitter := retrySleep, retryJitter
	retrySleep = func(ctx context.Context, d time.Duration) error {
		waits = append(waits, d)
		return ctx.Err()
	}
	retryJitter = func(n int64) int64 { return n - 1 }
	t.Cleanup(func() { retrySleep, retryJitter = oldSleep, oldJitter })
	return &waits
}

func retrying(n int) model.Settings {
	return model.Settings{Retry: &model.Retry{MaxRetries: n, InitialBackoff: 100 * time.Millisecond, MaxBackoff: 300 * time.Millisecond}}
}

func failing(err error) faketest.Response { return faketest.Response{Err: err} }

func TestRetrySucceedsWithinOneTurn(t *testing.T) {
	waits := recordSleeps(t)
	var starts, ends int
	hooks := hooks.Hooks{
		OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { starts++; return nil },
		OnLLMEnd:   func(context.Context, hooks.LLMEndInfo) error { ends++; return nil },
	}
	fake := faketest.New(failing(errRetryable), resp(faketest.WithUsage(faketest.TextResponse("ok"), 3, 4)))
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(2)), WithRunHooks(hooks))
	res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "ok" || res.Turns != 1 || fake.Calls() != 2 || starts != 1 || ends != 1 {
		t.Fatalf("res = %+v, err = %v, calls = %d, hooks = %d/%d", res, err, fake.Calls(), starts, ends)
	}
	if res.Usage.InputTokens != 3 || res.Usage.OutputTokens != 4 || len(*waits) != 1 {
		t.Fatalf("usage = %+v, waits = %v", res.Usage, *waits)
	}
}

func TestRetryClassification(t *testing.T) {
	recordSleeps(t)
	a := mustAgent(t, "a", agent.WithModel("m"))

	// Not retryable by default.
	fake := faketest.New(failing(errPermanent), text("never"))
	if _, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(3))).Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, errPermanent) || fake.Calls() != 1 {
		t.Fatalf("permanent: err = %v, calls = %d", err, fake.Calls())
	}
	// A plain error has no Retryable method.
	fake = faketest.New(failing(errors.New("plain")), text("never"))
	if _, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(3))).Run(context.Background(), a, items.UserMessage("hi")); err == nil || fake.Calls() != 1 {
		t.Fatalf("plain: err = %v, calls = %d", err, fake.Calls())
	}
	// Without a policy the default applies: 2 retries.
	fake = faketest.New(failing(errRetryable), failing(errRetryable), failing(errRetryable), text("never"))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, errRetryable) || fake.Calls() != 3 {
		t.Fatalf("no policy: err = %v, calls = %d", err, fake.Calls())
	}
	// A zero policy disables retrying, also over the default.
	fake = faketest.New(failing(errRetryable), text("never"))
	if _, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(model.Settings{Retry: &model.Retry{}})).Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, errRetryable) || fake.Calls() != 1 {
		t.Fatalf("zero policy: err = %v, calls = %d", err, fake.Calls())
	}
	// Exhaustion returns the last error.
	last := transientErr{retry: true, after: time.Millisecond}
	fake = faketest.New(failing(errRetryable), failing(errRetryable), failing(last), text("never"))
	_, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(2))).Run(context.Background(), a, items.UserMessage("hi"))
	var te transientErr
	if !errors.As(err, &te) || te != last || fake.Calls() != 3 {
		t.Fatalf("exhausted: err = %v, calls = %d", err, fake.Calls())
	}
}

func TestRetryShouldRetry(t *testing.T) {
	recordSleeps(t)
	var seen []model.RetryInput
	policy := model.Retry{MaxRetries: 2, InitialBackoff: 1, MaxBackoff: 1, ShouldRetry: func(_ context.Context, in model.RetryInput) bool {
		seen = append(seen, in)
		return in.Attempt == 0
	}}
	a := mustAgent(t, "a", agent.WithModel("m"))
	plain := errors.New("plain")
	fake := faketest.New(failing(plain), failing(plain), text("never"))
	_, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(model.Settings{Retry: &policy})).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, plain) || fake.Calls() != 2 || len(seen) != 2 || seen[1].Attempt != 1 || seen[0].Agent != a.Info() || !errors.Is(seen[0].Err, plain) {
		t.Fatalf("err = %v, calls = %d, seen = %+v", err, fake.Calls(), seen)
	}
	policy.ShouldRetry = func(context.Context, model.RetryInput) bool { panic("boom") }
	fake = faketest.New(failing(errRetryable), text("never"))
	if _, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(model.Settings{Retry: &policy})).Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, errRetryable) || fake.Calls() != 1 {
		t.Fatalf("panic: err = %v, calls = %d", err, fake.Calls())
	}
}

func TestRetryWaits(t *testing.T) {
	waits := recordSleeps(t)
	fake := faketest.New(failing(errRetryable), failing(errRetryable), failing(errRetryable),
		failing(transientErr{retry: true, after: 2 * time.Second}), failing(transientErr{retry: true, after: time.Hour}), text("ok"))
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(5)))
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	want := []time.Duration{100 * time.Millisecond, 200 * time.Millisecond, 300 * time.Millisecond, 2 * time.Second, maxRequestedRetryWait}
	if len(*waits) != len(want) {
		t.Fatalf("waits = %v", *waits)
	}
	for i := range want {
		if (*waits)[i] != want[i] {
			t.Fatalf("waits = %v, want %v", *waits, want)
		}
	}
	// Jitter keeps a wait within [half, full].
	p := &model.Retry{MaxRetries: 1, InitialBackoff: time.Second, MaxBackoff: time.Second}
	retryJitter = func(int64) int64 { return 0 }
	if d := retryWait(p, 0, errRetryable); d != 500*time.Millisecond {
		t.Fatalf("min jitter wait = %v", d)
	}
	huge := &model.Retry{MaxRetries: 80, InitialBackoff: time.Second, MaxBackoff: time.Duration(1<<62 + 1)}
	if d := retryWait(huge, 70, errRetryable); d <= 0 || d > huge.MaxBackoff {
		t.Fatalf("overflow guard: %v", d)
	}
}

func TestRetryCancelledWhileWaiting(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	old := retrySleep
	retrySleep = func(ctx context.Context, d time.Duration) error { cancel(); return old(ctx, time.Hour) }
	t.Cleanup(func() { retrySleep = old })
	fake := faketest.New(failing(errRetryable), text("never"))
	start := time.Now()
	_, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(2))).Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || fake.Calls() != 1 || time.Since(start) > time.Second {
		t.Fatalf("err = %v, calls = %d", err, fake.Calls())
	}
}

func TestRetryStreaming(t *testing.T) {
	recordSleeps(t)
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := func(f *faketest.StreamingProvider) *Runner {
		return mustRunner(t, WithProvider(f), WithDefaultModelSettings(retrying(2)))
	}
	before := faketest.NewStreaming(faketest.Stream{Err: errRetryable}, faketest.TextStream("o", "k"))
	st := mustStream(t, r(before), a, "hi")
	assertOrder(t, collect(st), "agent:a", "raw:o", "raw:k", "item:message_output_created:ok", "finished:ok")
	after := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("partial"), Err: errRetryable}, faketest.TextStream("never"))
	st = mustStream(t, r(after), a, "hi")
	collect(st)
	if _, streams, _ := after.Counts(); streams != 1 {
		t.Fatalf("after delta: %d stream calls", streams)
	}
	if _, err := st.Result(); !errors.Is(err, errRetryable) {
		t.Fatalf("after delta: err = %v", err)
	}
	if _, streams, _ := before.Counts(); streams != 2 {
		t.Fatalf("before delta: %d stream calls", streams)
	}
}

func TestRetryNestedAndAgentOverride(t *testing.T) {
	recordSleeps(t)
	child := mustAgent(t, "C", agent.WithModel("c"))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "c", "task")), text("done")},
		"c": {failing(errRetryable), text("child")},
	})
	if _, err := runWith(t, fake, parent, "hi", WithDefaultModelSettings(retrying(1))); err != nil {
		t.Fatalf("nested: %v", err)
	}
	noRetry := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Retry: &model.Retry{}}))
	f := faketest.New(failing(errRetryable), text("never"))
	if _, err := mustRunner(t, WithProvider(f), WithDefaultModelSettings(retrying(3))).Run(context.Background(), noRetry, items.UserMessage("hi")); !errors.Is(err, errRetryable) || f.Calls() != 1 {
		t.Fatalf("agent override: err = %v, calls = %d", err, f.Calls())
	}
}

func TestRetryStartsNoGoroutine(t *testing.T) {
	var stacks string
	old := retrySleep
	retrySleep = func(ctx context.Context, d time.Duration) error {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return nil
	}
	t.Cleanup(func() { retrySleep = old })
	fake := faketest.New(failing(errRetryable), text("ok"))
	if _, err := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(1))).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
}

func TestDefaultRetry(t *testing.T) {
	p := model.DefaultRetry()
	if err := p.Validate(); err != nil || p.MaxRetries != 2 || p.InitialBackoff != 500*time.Millisecond || p.MaxBackoff != 8*time.Second || p.ShouldRetry != nil {
		t.Fatalf("got %+v, %v", p, err)
	}
	p.MaxRetries = 50
	if model.DefaultRetry().MaxRetries != 2 || defaultRetry.MaxRetries != 2 {
		t.Fatal("DefaultRetry shares its value")
	}
}
