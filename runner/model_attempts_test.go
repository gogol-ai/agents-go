package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

func TestMaxModelAttemptsOption(t *testing.T) {
	fake := faketest.New()
	if r := mustRunner(t, WithProvider(fake)); r.config.MaxModelAttempts != 0 {
		t.Errorf("default = %d, want unlimited", r.config.MaxModelAttempts)
	}
	if r := mustRunner(t, WithProvider(fake), WithMaxModelAttempts(3)); r.config.MaxModelAttempts != 3 {
		t.Errorf("set = %d", r.config.MaxModelAttempts)
	}
	for _, n := range []int{0, -1} {
		if _, err := New(WithProvider(fake), WithMaxModelAttempts(n)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%d: %v", n, err)
		}
	}
}

func TestMaxModelAttemptsLimitsTurns(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(calls(hcall("c1", "t")), calls(hcall("c2", "t")), calls(hcall("c3", "t")), text("done"))
	_, err := runWith(t, fake, a, "hi", WithMaxModelAttempts(2))
	if !errors.Is(err, ErrModelAttemptsExceeded) || errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("err = %v", err)
	}
	if fake.Calls() != 2 || n.Load() != 2 {
		t.Errorf("provider calls = %d, tool runs = %d, want 2 and 2", fake.Calls(), n.Load())
	}
	// Exactly the limit succeeds.
	fake = faketest.New(calls(hcall("c1", "t")), text("done"))
	if res, err := runWith(t, fake, a, "hi", WithMaxModelAttempts(2)); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

func TestMaxModelAttemptsCountsRetries(t *testing.T) {
	waits := recordSleeps(t)
	a := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(failing(errRetryable), failing(errRetryable), failing(errRetryable), text("never"))
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(5)), WithMaxModelAttempts(2))
	_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, ErrModelAttemptsExceeded) || !errors.Is(err, errRetryable) {
		t.Fatalf("err = %v, want the limit and the provider's error", err)
	}
	if fake.Calls() != 2 || len(*waits) != 1 {
		t.Errorf("calls = %d, waits = %v: want 2 calls and no wait for the retry that cannot run", fake.Calls(), *waits)
	}
	// Without the limit the same script succeeds on the fourth attempt.
	fake = faketest.New(failing(errRetryable), failing(errRetryable), failing(errRetryable), text("ok"))
	r = mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(5)))
	if res, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil || res.FinalOutput != "ok" || res.Turns != 1 {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

func TestMaxModelAttemptsCountsNestedExecutions(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("p1", "ask_c", "q")), text("done")},
		"c": {calls(hcall("c1", "c_tool")), text("answer")},
	})
	// The root's two calls and the child's two make four attempts.
	_, err := runWith(t, fake, f.p, "hi", WithMaxModelAttempts(3), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if !errors.Is(err, ErrModelAttemptsExceeded) {
		t.Fatalf("err = %v: a nested failure must fail the root Run", err)
	}
	fake = routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("p1", "ask_c", "q")), text("done")},
		"c": {calls(hcall("c1", "c_tool")), text("answer")},
	})
	if res, err := runWith(t, fake, f.p, "hi", WithMaxModelAttempts(4)); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

func TestMaxModelAttemptsSurvivesPause(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})),
		WithMaxModelAttempts(1))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil || !strings.Contains(string(data), `"model_attempts":1`) {
		t.Fatalf("state JSON %s (%v)", data, err)
	}
	var loaded RunState
	if err := json.Unmarshal(data, &loaded); err != nil {
		t.Fatal(err)
	}
	// The resumed Run has spent its one attempt: the next turn cannot start.
	fake := faketest.New(text("done"))
	_, err = mustRunner(t, WithProvider(fake), WithMaxModelAttempts(1)).Resume(context.Background(), ag, &loaded)
	if !errors.Is(err, ErrModelAttemptsExceeded) || fake.Calls() != 0 {
		t.Fatalf("err = %v, calls = %d", err, fake.Calls())
	}
	// With room left, it continues.
	var again RunState
	_ = json.Unmarshal(data, &again)
	if res, err := mustRunner(t, WithProvider(faketest.New(text("done"))), WithMaxModelAttempts(2)).
		Resume(context.Background(), ag, &again); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	// A state written before the field existed loads with no attempts.
	var old RunState
	if err := json.Unmarshal([]byte(strings.Replace(string(data), `"model_attempts":1,`, ``, 1)), &old); err != nil {
		t.Fatal(err)
	}
	if old.cp.ModelAttempts != 0 {
		t.Errorf("attempts = %d", old.cp.ModelAttempts)
	}
	bad := strings.Replace(string(data), `"model_attempts":1`, `"model_attempts":-1`, 1)
	if err := json.Unmarshal([]byte(bad), &old); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("negative attempts: %v", err)
	}
}

func TestMaxModelAttemptsExhaustedBeforeModelHooks(t *testing.T) {
	var n atomic.Int32
	var starts, ends int
	hooks := hooks.Hooks{
		// A failing start hook would hide the limit, were it to run for the
		// call the limit forbids.
		OnLLMStart: func(context.Context, hooks.LLMStartInfo) error {
			starts++
			if starts > 1 {
				return errors.New("start hook ran for a call the limit forbids")
			}
			return nil
		},
		OnLLMEnd: func(context.Context, hooks.LLMEndInfo) error { ends++; return nil },
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(withUsage(calls(hcall("c1", "t")), 10, 5), text("never"))
	_, err := runWith(t, fake, a, "hi", WithMaxModelAttempts(1), WithRunHooks(hooks))
	if !errors.Is(err, ErrModelAttemptsExceeded) {
		t.Fatalf("err = %v, want the limit, not a hook failure", err)
	}
	if starts != 1 || ends != 1 || fake.Calls() != 1 || n.Load() != 1 {
		t.Errorf("starts=%d ends=%d provider calls=%d tool runs=%d, want 1 each", starts, ends, fake.Calls(), n.Load())
	}
	// The usage of the response received before the failure stays available.
	if u, ok := UsageFromError(err); !ok || u != (model.Usage{InputTokens: 10, OutputTokens: 5, TotalTokens: 15}) {
		t.Errorf("usage = %+v, %v", u, ok)
	}
}

func TestMaxModelAttemptsTurnLimitsComeFirst(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(calls(hcall("c1", "t")), text("never"))
	// The total limit is raised so that only the local one is exhausted.
	_, err := runWith(t, fake, a, "hi", WithMaxModelAttempts(1), WithMaxTurns(1), WithMaxTotalTurns(2))
	if !errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrTotalTurnsExceeded) || errors.Is(err, ErrModelAttemptsExceeded) {
		t.Fatalf("err = %v, want the local turn limit alone", err)
	}
	fake = faketest.New(calls(hcall("c1", "t")), text("never"))
	_, err = runWith(t, fake, a, "hi", WithMaxModelAttempts(1), WithMaxTotalTurns(1))
	if !errors.Is(err, ErrTotalTurnsExceeded) || errors.Is(err, ErrModelAttemptsExceeded) {
		t.Fatalf("err = %v, want the total turn limit", err)
	}
}

func TestMaxModelAttemptsNestedFailureIsFatal(t *testing.T) {
	// The child's second call is the one the limit forbids. StopOnFirstTool
	// would end the parent with the tool's result if the failure were
	// absorbed, without another model call that could fail on its own.
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(countingTool(t, "c_tool", new(atomic.Int32))))
	for name, policy := range policies {
		t.Run(name, func(t *testing.T) {
			var pTool atomic.Int32
			parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithToolUseBehavior(agent.StopOnFirstTool()),
				agent.WithTools(countingTool(t, "p_tool", &pTool)),
				agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
			fake := routedProvider(map[string][]faketest.Response{
				"p": {calls(atcall("p1", "ask_c", "q"), hcall("p2", "p_tool")), text("never")},
				"c": {calls(hcall("c1", "c_tool")), text("never")},
			})
			res, err := runWith(t, fake, parent, "hi", WithMaxModelAttempts(2), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if !errors.Is(err, ErrModelAttemptsExceeded) || errors.Is(err, ErrAgentToolFailed) || res != nil {
				t.Fatalf("res = %v, err = %v: the nested failure must fail the root Run as it is", res, err)
			}
			if got := pTool.Load(); got != 0 {
				t.Errorf("parent tool ran %d times after the fatal error", got)
			}
			if len(requestsFor(fake, "p")) != 1 || len(requestsFor(fake, "c")) != 1 {
				t.Errorf("parent calls = %d, child calls = %d", len(requestsFor(fake, "p")), len(requestsFor(fake, "c")))
			}
		})
	}
}

func TestMaxModelAttemptsSharedWithHandoffs(t *testing.T) {
	var n atomic.Int32
	a, _ := pair(t, &n, &n)
	script := func() *faketest.Provider {
		return faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
	}
	fake := script()
	_, err := runWith(t, fake, a, "hi", WithMaxModelAttempts(1))
	if !errors.Is(err, ErrModelAttemptsExceeded) || fake.Calls() != 1 {
		t.Fatalf("err = %v, calls = %d: the handed-off Agent shares the budget", err, fake.Calls())
	}
	if res, err := runWith(t, script(), a, "hi", WithMaxModelAttempts(2)); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

func TestMaxModelAttemptsPermanentErrorOnLastAttempt(t *testing.T) {
	recordSleeps(t)
	a := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(failing(errRetryable), failing(errPermanent))
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(5)), WithMaxModelAttempts(2))
	_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, errPermanent) || errors.Is(err, ErrModelAttemptsExceeded) {
		t.Fatalf("err = %v, want the provider's error alone", err)
	}
}

func TestMaxModelAttemptsStreamingRetries(t *testing.T) {
	waits := recordSleeps(t)
	a := mustAgent(t, "a", agent.WithModel("m"))
	run := func(limit int, script ...faketest.Stream) (*faketest.StreamingProvider, error) {
		p := faketest.NewStreaming(script...)
		r := mustRunner(t, WithProvider(p), WithDefaultModelSettings(retrying(5)), WithMaxModelAttempts(limit))
		s := mustStream(t, r, a, "hi")
		collect(s)
		_, err := s.Result()
		return p, err
	}
	p, err := run(2, faketest.Stream{Err: errRetryable}, faketest.Stream{Err: errRetryable}, faketest.Stream{Response: faketest.TextResponse("never")})
	if !errors.Is(err, ErrModelAttemptsExceeded) || !errors.Is(err, errRetryable) || streamCount(p) != 2 {
		t.Fatalf("err = %v, streams = %d, want the limit after two attempts", err, streamCount(p))
	}
	if len(*waits) != 1 {
		t.Errorf("waits = %v, want none for the retry that cannot run", *waits)
	}
	if _, err := run(2, faketest.Stream{Err: errRetryable}, faketest.Stream{Response: faketest.TextResponse("ok")}); err != nil {
		t.Fatalf("a retry within the limit: %v", err)
	}
}

func TestMaxModelAttemptsCountsRetriesAcrossPause(t *testing.T) {
	recordSleeps(t)
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	fake := faketest.New(failing(errRetryable), failing(errRetryable),
		faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(retrying(5)), WithMaxModelAttempts(5))
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil || !strings.Contains(string(data), `"model_attempts":3`) {
		t.Fatalf("state JSON %s (%v): the retries count", data, err)
	}
	// Resumed under a limit below what was already spent, the Run cannot
	// call the provider again.
	var loaded RunState
	if err := json.Unmarshal(data, &loaded); err != nil {
		t.Fatal(err)
	}
	next := faketest.New(text("never"))
	_, err = mustRunner(t, WithProvider(next), WithMaxModelAttempts(2)).Resume(context.Background(), ag, &loaded)
	if !errors.Is(err, ErrModelAttemptsExceeded) || next.Calls() != 0 {
		t.Fatalf("err = %v, calls = %d", err, next.Calls())
	}
}

func streamCount(p *faketest.StreamingProvider) int {
	_, streams, _ := p.Counts()
	return streams
}
