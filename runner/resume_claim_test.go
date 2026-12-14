package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// claimStore is an in-memory claim store: the first claim of a pause ID
// wins, later ones fail.
type claimStore struct {
	mu      sync.Mutex
	claimed map[string]bool
	claims  []ResumeClaim
}

var errClaimed = errors.New("already claimed")

func (s *claimStore) claim(_ context.Context, c ResumeClaim) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.claims = append(s.claims, c)
	if s.claimed == nil {
		s.claimed = map[string]bool{}
	}
	if s.claimed[c.PauseID] {
		return errClaimed
	}
	s.claimed[c.PauseID] = true
	return nil
}

func (s *claimStore) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.claims)
}

// riskyAgent has a tool "risky" that needs approval and logs to rec.
func riskyAgent(t *testing.T, rec *recorder) *agent.Agent {
	t.Helper()
	return mustAgent(t, "a", agent.WithModel("m"),
		agent.WithTools(logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))))
}

// pausedData runs ag until it pauses on c1, approves it, and returns the
// state's JSON.
func pausedData(t *testing.T, ag *agent.Agent) []byte {
	t.Helper()
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
	ie := pausedRun(t, r, ag)
	if err := ie.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	return mustJSON(t, ie.State)
}

// claimRunner is a Runner answering "done" once, with claim as its claim
// function and extra options.
func claimRunner(t *testing.T, claim ResumeClaimFunc, opts ...Option) *Runner {
	t.Helper()
	opts = append([]Option{WithProvider(faketest.New(text("done")))}, opts...)
	if claim != nil {
		opts = append(opts, WithResumeClaim(claim))
	}
	return mustRunner(t, opts...)
}

// stripIdentities removes the given identity fields from a state's JSON.
func stripIdentities(t *testing.T, data []byte, fields ...string) []byte {
	t.Helper()
	var m map[string]json.RawMessage
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal(err)
	}
	for _, f := range fields {
		delete(m, f)
	}
	return mustJSON(t, m)
}

func TestWithResumeClaimOption(t *testing.T) {
	fake := faketest.New()
	fn := func(context.Context, ResumeClaim) error { return nil }
	if _, err := New(WithProvider(fake), WithResumeClaim(nil)); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil: %v", err)
	}
	if _, err := New(WithProvider(fake), WithResumeClaim(fn), WithResumeClaim(fn)); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("twice: %v", err)
	}
}

func TestRunAndPauseIdentities(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	r := mustRunner(t, WithProvider(faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))},
		faketest.Response{Response: callsResp(fc("c2", "risky", `{"n":2}`))},
		text("done"))))
	ie := pausedRun(t, r, ag)
	runID, pauseID := ie.State.RunID(), ie.State.PauseID()
	if !validID(string(runID)) || !validID(pauseID) {
		t.Fatalf("RunID %q, PauseID %q: want 32 lowercase hex characters", runID, pauseID)
	}
	_ = ie.State.Approve("c1")
	data := mustJSON(t, ie.State)
	a, b := loadState(t, data), loadState(t, data)
	if a.RunID() != runID || b.RunID() != runID || a.PauseID() != pauseID || b.PauseID() != pauseID {
		t.Fatalf("copies: %q/%q and %q/%q, want %q/%q", a.RunID(), a.PauseID(), b.RunID(), b.PauseID(), runID, pauseID)
	}

	// A second pause keeps the Run ID and gets a new pause ID.
	_, err := r.Resume(context.Background(), ag, a)
	var ie2 *InterruptedError
	if !errors.As(err, &ie2) {
		t.Fatalf("second resume: %v", err)
	}
	if ie2.State.RunID() != runID || ie2.State.PauseID() == pauseID || !validID(ie2.State.PauseID()) {
		t.Fatalf("second pause: %q/%q", ie2.State.RunID(), ie2.State.PauseID())
	}
	_ = ie2.State.Approve("c2")
	res, err := r.Resume(context.Background(), ag, ie2.State)
	if err != nil {
		t.Fatal(err)
	}
	if res.RunID != runID {
		t.Errorf("result RunID = %q, want %q", res.RunID, runID)
	}

	// Different Runs have different IDs.
	r2 := mustRunner(t, WithProvider(faketest.New(text("x"), text("y"))))
	plain := mustAgent(t, "p", agent.WithModel("m"))
	x, err := r2.Run(context.Background(), plain, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	y, err := r2.Run(context.Background(), plain, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if x.RunID == y.RunID || !validID(string(x.RunID)) {
		t.Errorf("Run IDs %q and %q", x.RunID, y.RunID)
	}
}

func TestIdentitiesAreSerializedAsAPair(t *testing.T) {
	data := pausedData(t, riskyAgent(t, &recorder{}))
	malformed := bytes.Replace(data, []byte(`"pause_id":"`), []byte(`"pause_id":"X`), 1)
	with := func(field, value string) []byte {
		var m map[string]json.RawMessage
		if err := json.Unmarshal(data, &m); err != nil {
			t.Fatal(err)
		}
		m[field] = json.RawMessage(value)
		return mustJSON(t, m)
	}
	cases := map[string][]byte{
		"pause ID alone":     stripIdentities(t, data, "run_id"),
		"run ID alone":       stripIdentities(t, data, "pause_id"),
		"neither":            stripIdentities(t, data, "run_id", "pause_id"),
		"malformed pause ID": malformed,
		"empty run ID":       with("run_id", `""`),
		"empty pause ID":     with("pause_id", `""`),
		"null run ID":        with("run_id", `null`),
		"null pause ID":      with("pause_id", `null`),
		"uppercase run ID":   with("run_id", `"0123456789ABCDEF0123456789ABCDEF"`),
		"short pause ID":     with("pause_id", `"0123456789abcdef"`),
	}
	for name, d := range cases {
		var st RunState
		if err := json.Unmarshal(d, &st); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("%s: %v, want ErrInvalidRunState", name, err)
		}
	}
	var st RunState
	if err := json.Unmarshal(with("run_id", `"0123456789abcdef0123456789abcdef"`), &st); err != nil {
		t.Errorf("valid replaced run ID: %v", err)
	}
}

func TestClaimComesBeforeTheBatch(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	data := pausedData(t, ag)
	st := loadState(t, data)
	var got ResumeClaim
	claim := func(_ context.Context, c ResumeClaim) error {
		rec.add("claim")
		got = c
		return nil
	}
	h := hooks.Hooks{OnToolStart: func(context.Context, hooks.ToolStartInfo) error { rec.add("hook"); return nil }}
	if _, err := claimRunner(t, claim, WithRunHooks(h)).Resume(context.Background(), ag, st); err != nil {
		t.Fatal(err)
	}
	if log := rec.get(); !slices.Equal(log, []string{"claim", "hook", "risky:1"}) {
		t.Errorf("order = %v", log)
	}
	want := ResumeClaim{RunID: st.RunID(), PauseID: st.PauseID(), Agent: "a",
		Calls: []ClaimedCall{{CallID: "c1", Tool: "risky", Status: CallApproved}}}
	if got.RunID != want.RunID || got.PauseID != want.PauseID || got.Agent != want.Agent || !slices.Equal(got.Calls, want.Calls) {
		t.Errorf("claim = %+v, want %+v", got, want)
	}
}

func TestClaimInEveryResumeEntryPoint(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	paused := func(t *testing.T) (session.Session, *RunState) {
		sess := session.NewMemory()
		r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
		_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
		var ie *InterruptedError
		if !errors.As(err, &ie) {
			t.Fatal(err)
		}
		_ = ie.State.Approve("c1")
		return sess, ie.State
	}
	drain := func(s *RunStream, err error) error {
		if err != nil {
			return err
		}
		for range s.Events() {
		}
		_, err = s.Result()
		return err
	}
	entries := map[string]func(t *testing.T, r *Runner) error{
		"Resume": func(t *testing.T, r *Runner) error {
			_, err := r.Resume(context.Background(), ag, loadState(t, pausedData(t, ag)))
			return err
		},
		"ResumeStreamed": func(t *testing.T, r *Runner) error {
			return drain(r.ResumeStreamed(context.Background(), ag, loadState(t, pausedData(t, ag))))
		},
		"ResumeWithSession": func(t *testing.T, r *Runner) error {
			sess, st := paused(t)
			_, err := r.Resume(context.Background(), ag, st, WithSession(sess))
			return err
		},
		"ResumeStreamedWithSession": func(t *testing.T, r *Runner) error {
			sess, st := paused(t)
			return drain(r.ResumeStreamed(context.Background(), ag, st, WithSession(sess)))
		},
	}
	for name, resume := range entries {
		t.Run(name, func(t *testing.T) {
			store := &claimStore{}
			if err := resume(t, claimRunner(t, store.claim)); err != nil {
				t.Fatal(err)
			}
			if store.count() != 1 {
				t.Errorf("claims = %d, want 1", store.count())
			}
		})
	}
}

func TestRefusedBeforeTheClaim(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	store := &claimStore{}
	r := claimRunner(t, store.claim)

	t.Run("done context", func(t *testing.T) {
		st := loadState(t, pausedData(t, ag))
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := r.Resume(ctx, ag, st); !errors.Is(err, context.Canceled) || st.consumed {
			t.Fatalf("err = %v, consumed = %v", err, st.consumed)
		}
	})
	t.Run("agent the batch no longer fits", func(t *testing.T) {
		st := loadState(t, pausedData(t, ag))
		other := mustAgent(t, "a", agent.WithModel("m"))
		if _, err := r.Resume(context.Background(), other, st); !errors.Is(err, ErrInvalidRunState) || st.consumed {
			t.Fatalf("err = %v, consumed = %v", err, st.consumed)
		}
	})
	t.Run("session at another version", func(t *testing.T) {
		sess := session.NewMemory()
		pr := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
		_, err := pr.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
		var ie *InterruptedError
		if !errors.As(err, &ie) {
			t.Fatal(err)
		}
		_ = ie.State.Approve("c1")
		if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "other"}}); err != nil {
			t.Fatal(err)
		}
		if _, err := r.Resume(context.Background(), ag, ie.State, WithSession(sess)); !errors.Is(err, session.ErrConflict) || ie.State.consumed {
			t.Fatalf("err = %v, consumed = %v", err, ie.State.consumed)
		}
	})
	if store.count() != 0 || len(rec.get()) != 0 {
		t.Errorf("claims = %d, ran = %v", store.count(), rec.get())
	}
}

// TestContextDoneRightBeforeClaim checks the claim point itself: a context
// that is done once the batch is prepared releases the state without a
// claim.
func TestContextDoneRightBeforeClaim(t *testing.T) {
	store := &claimStore{}
	r := claimRunner(t, store.claim)
	src := &RunState{consumed: true, cp: checkpoint{PauseID: newRandomID()}}
	replay := &pendingBatch{source: src}
	state := newRunState(mustAgent(t, "a", agent.WithModel("m")), "go")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := r.claimResume(ctx, state, replay, nil)
	if !errors.Is(err, context.Canceled) || errors.Is(err, ErrResumeClaimRejected) || store.count() != 0 || src.consumed {
		t.Fatalf("err = %v, claims = %d, consumed = %v", err, store.count(), src.consumed)
	}
}

func TestContextDoneWhenClaimSucceeds(t *testing.T) {
	rec := &recorder{}
	var guarded bool
	guard := mustToolInputGuard(t, func(tool.InputGuardrailInput) { guarded = true })
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "risky",
		tool.WithNeedsApproval(tool.RequireApproval()), tool.WithInputGuardrails(guard))))
	st := loadState(t, pausedData(t, ag))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	claim := func(context.Context, ResumeClaim) error { cancel(); return nil }
	var hooked bool
	h := hooks.Hooks{OnToolStart: func(context.Context, hooks.ToolStartInfo) error { hooked = true; return nil }}
	r := claimRunner(t, claim, WithRunHooks(h))
	_, err := r.Resume(ctx, ag, st)
	if !errors.Is(err, context.Canceled) || errors.Is(err, ErrResumeClaimRejected) {
		t.Fatalf("err = %v, want a cancellation", err)
	}
	if guarded || hooked || len(rec.get()) != 0 {
		t.Errorf("guardrail ran = %v, hook fired = %v, ran = %v", guarded, hooked, rec.get())
	}
	if _, err := r.Resume(context.Background(), ag, st); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("resume of a claimed state: %v, want ErrInvalidRunState", err)
	}
}

func TestClaimOfAMixedBatch(t *testing.T) {
	rec := &recorder{}
	free := logTool(t, rec, "free")
	ag := mustAgent(t, "a", agent.WithModel("m"),
		agent.WithTools(logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval())), free))
	opts := []Option{WithToolErrorPolicy(ToolErrorPolicy{NotFound: ReturnErrorToModel, Arguments: ReturnErrorToModel})}
	first := faketest.Response{Response: callsResp(
		fc("c1", "risky", `{"n":1}`), fc("c2", "risky", `{"n":2}`), fc("c3", "free", `{"n":3}`),
		fc("c4", "ghost", `{}`), fc("c5", "free", `{"n":"x"}`))}
	r := mustRunner(t, append([]Option{WithProvider(faketest.New(first))}, opts...)...)
	ie := pausedRun(t, r, ag)
	_ = ie.State.Approve("c1")
	_ = ie.State.Reject("c2", "no")
	store := &claimStore{}
	if _, err := claimRunner(t, store.claim, opts...).Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	want := []ClaimedCall{
		{"c1", "risky", CallApproved}, {"c2", "risky", CallRejected}, {"c3", "free", CallNotRequired},
		{"c4", "ghost", CallUnresolved}, {"c5", "free", CallInvalidArguments},
	}
	if got := store.claims[0].Calls; !slices.Equal(got, want) {
		t.Errorf("calls = %+v\nwant    %+v", got, want)
	}
}

func TestClaimStatusReflectsThePreparedBatch(t *testing.T) {
	rec := &recorder{}
	strict := func(name string, opts ...tool.Option) *tool.Function {
		fnTool, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object","properties":{"n":{"type":"string"}},"required":["n"]}`),
			func(context.Context, map[string]any) (string, error) { rec.add(name); return "ok", nil }, opts...)
		if err != nil {
			t.Fatal(err)
		}
		return fnTool
	}
	needs := tool.WithNeedsApproval(tool.RequireApproval())
	before := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "risky", needs)))
	after := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strict("risky", needs)))
	opt := WithToolErrorPolicy(ToolErrorPolicy{Arguments: ReturnErrorToModel})
	for _, approve := range []bool{true, false} {
		r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})), opt)
		ie := pausedRun(t, r, before)
		want := CallInvalidArguments
		if approve {
			_ = ie.State.Approve("c1")
		} else {
			_ = ie.State.Reject("c1", "no")
			want = CallRejected
		}
		store := &claimStore{}
		if _, err := claimRunner(t, store.claim, opt).Resume(context.Background(), after, ie.State); err != nil {
			t.Fatal(err)
		}
		if got := store.claims[0].Calls[0].Status; got != want {
			t.Errorf("approved %v: status %q, want %q", approve, got, want)
		}
	}
	if len(rec.get()) != 0 {
		t.Errorf("ran = %v", rec.get())
	}
}

func TestAnotherWorkerHoldsTheClaim(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	data := pausedData(t, ag)
	store := &claimStore{}
	errs := make([]error, 2)
	var wg sync.WaitGroup
	for i := range errs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, errs[i] = claimRunner(t, store.claim).Resume(context.Background(), ag, loadState(t, data))
		}()
	}
	wg.Wait()
	ok, rejected := 0, 0
	for _, err := range errs {
		switch {
		case err == nil:
			ok++
		case errors.Is(err, ErrResumeClaimRejected) && errors.Is(err, errClaimed):
			rejected++
		default:
			t.Errorf("err = %v", err)
		}
	}
	if ok != 1 || rejected != 1 || len(rec.get()) != 1 {
		t.Errorf("succeeded %d, rejected %d, ran %v", ok, rejected, rec.get())
	}
}

func TestConcurrentClaimsOfOneRunner(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	store := &claimStore{}
	r := mustRunner(t, WithProvider(faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		return faketest.TextResponse("done"), nil
	})), WithResumeClaim(store.claim))
	states := []*RunState{loadState(t, pausedData(t, ag)), loadState(t, pausedData(t, ag))}
	var wg sync.WaitGroup
	for _, st := range states {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := r.Resume(context.Background(), ag, st); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if store.count() != 2 || len(rec.get()) != 2 {
		t.Errorf("claims = %d, ran = %v", store.count(), rec.get())
	}
}

func TestClaimRejection(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)

	t.Run("panic", func(t *testing.T) {
		st := loadState(t, pausedData(t, ag))
		claim := func(context.Context, ResumeClaim) error { panic("secret-value") }
		_, err := claimRunner(t, claim).Resume(context.Background(), ag, st)
		if !errors.Is(err, ErrResumeClaimRejected) || strings.Contains(err.Error(), "secret-value") {
			t.Fatalf("err = %v", err)
		}
		if st.consumed || len(rec.get()) != 0 {
			t.Fatalf("consumed = %v, ran = %v", st.consumed, rec.get())
		}
		// The released state resumes with an accepting claim.
		if _, err := claimRunner(t, (&claimStore{}).claim).Resume(context.Background(), ag, st); err != nil {
			t.Fatal(err)
		}
		if len(rec.get()) != 1 {
			t.Errorf("ran = %v", rec.get())
		}
	})
	t.Run("usage and uncertain outcome", func(t *testing.T) {
		data := pausedUnderBudget(t, ag, usage(70, 0))
		store := &claimStore{}
		// The store commits, then the function reports an error, as after a
		// lost connection.
		claim := func(ctx context.Context, c ResumeClaim) error {
			_ = store.claim(ctx, c)
			return errors.New("connection lost")
		}
		st := loadState(t, data)
		_, err := claimRunner(t, claim).Resume(context.Background(), ag, st)
		if !errors.Is(err, ErrResumeClaimRejected) || st.consumed {
			t.Fatalf("err = %v, consumed = %v", err, st.consumed)
		}
		if u, ok := UsageFromError(err); !ok || u.TotalTokens != 70 {
			t.Errorf("usage = %+v, %v", u, ok)
		}
		// The store holds the claim, so a retry through it is refused.
		if _, err := claimRunner(t, store.claim).Resume(context.Background(), ag, st); !errors.Is(err, errClaimed) {
			t.Errorf("retry: %v", err)
		}
	})
}

func TestClaimErrorsAreNotHiddenByCancellation(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)

	t.Run("context error", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		claim := func(ctx context.Context, _ ResumeClaim) error { cancel(); return ctx.Err() }
		_, err := claimRunner(t, claim).Resume(ctx, ag, loadState(t, pausedData(t, ag)))
		if !errors.Is(err, ErrResumeClaimRejected) || !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("other error with a done context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		claim := func(context.Context, ResumeClaim) error { cancel(); return errClaimed }
		_, err := claimRunner(t, claim).Resume(ctx, ag, loadState(t, pausedData(t, ag)))
		if !errors.Is(err, ErrResumeClaimRejected) || !errors.Is(err, errClaimed) || !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("duration limit", func(t *testing.T) {
		claim := func(ctx context.Context, _ ResumeClaim) error { <-ctx.Done(); return ctx.Err() }
		r := claimRunner(t, claim, WithMaxDuration(50*time.Millisecond))
		_, err := r.Resume(context.Background(), ag, loadState(t, pausedData(t, ag)))
		if !errors.Is(err, ErrResumeClaimRejected) || !errors.Is(err, ErrDurationExceeded) {
			t.Fatalf("err = %v", err)
		}
	})
	if len(rec.get()) != 0 {
		t.Errorf("ran = %v", rec.get())
	}
}

func TestClaimedStateIsUsed(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	st := loadState(t, pausedData(t, ag))
	failing := errors.New("hook failed")
	h := hooks.Hooks{OnToolStart: func(context.Context, hooks.ToolStartInfo) error { return failing }}
	r := claimRunner(t, (&claimStore{}).claim, WithRunHooks(h))
	if _, err := r.Resume(context.Background(), ag, st); !errors.Is(err, failing) {
		t.Fatalf("err = %v", err)
	}
	if _, err := r.Resume(context.Background(), ag, st); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("second resume: %v", err)
	}
}

func TestClaimInStreamingResumes(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)

	t.Run("failure as terminal outcome", func(t *testing.T) {
		claim := func(context.Context, ResumeClaim) error { return errClaimed }
		s, err := claimRunner(t, claim).ResumeStreamed(context.Background(), ag, loadState(t, pausedData(t, ag)))
		if err != nil {
			t.Fatal(err)
		}
		var first StreamEvent
		for ev := range s.Events() {
			if first == nil {
				first = ev
			}
		}
		if _, ok := first.(AgentUpdatedEvent); !ok {
			t.Errorf("first event = %T", first)
		}
		if _, err := s.Result(); !errors.Is(err, ErrResumeClaimRejected) {
			t.Errorf("result: %v", err)
		}
	})
	t.Run("never ranged over", func(t *testing.T) {
		store := &claimStore{}
		if _, err := claimRunner(t, store.claim).ResumeStreamed(context.Background(), ag, loadState(t, pausedData(t, ag))); err != nil {
			t.Fatal(err)
		}
		if store.count() != 0 {
			t.Errorf("claims = %d", store.count())
		}
	})
	t.Run("consumer stops at the first event", func(t *testing.T) {
		store := &claimStore{}
		s, err := claimRunner(t, store.claim).ResumeStreamed(context.Background(), ag, loadState(t, pausedData(t, ag)))
		if err != nil {
			t.Fatal(err)
		}
		for range s.Events() {
			break
		}
		if store.count() != 0 {
			t.Errorf("claims = %d", store.count())
		}
	})
	if len(rec.get()) != 0 {
		t.Errorf("ran = %v", rec.get())
	}
}

// probe is a function tool that records the call information of each call.
type probe struct {
	mu    sync.Mutex
	infos []tool.CallInfo
	inner func(ctx context.Context) error
}

func (p *probe) tool(t *testing.T, name string, opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) {
			info, ok := tool.CallInfoFromContext(ctx)
			if !ok {
				return "", errors.New("no call info")
			}
			p.mu.Lock()
			p.infos = append(p.infos, info)
			p.mu.Unlock()
			if p.inner != nil {
				if err := p.inner(ctx); err != nil {
					return "", err
				}
			}
			return "ok", nil
		}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func (p *probe) keys() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []string
	for _, i := range p.infos {
		out = append(out, i.Key())
	}
	return out
}

func TestCallInformation(t *testing.T) {
	t.Run("root call", func(t *testing.T) {
		p := &probe{}
		ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(p.tool(t, "probe")))
		r := mustRunner(t, WithProvider(faketest.New(calls(fc("c1", "probe", `{}`)), text("done"))))
		res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
		if err != nil {
			t.Fatal(err)
		}
		info := p.infos[0]
		if info.RunID != res.RunID || info.ExecutionID != "" || info.CallID != "c1" ||
			info.Execution.RunID != res.RunID || info.Execution.Agent.Name != "a" {
			t.Errorf("info = %+v", info)
		}
		if info.Key() != string(res.RunID)+"::c1" {
			t.Errorf("key = %q", info.Key())
		}
	})
	t.Run("unrelated context", func(t *testing.T) {
		if _, ok := tool.CallInfoFromContext(context.Background()); ok {
			t.Error("call info in a plain context")
		}
	})
	t.Run("concurrent batch", func(t *testing.T) {
		p := &probe{}
		ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(p.tool(t, "probe")))
		r := mustRunner(t, WithToolConcurrency(2),
			WithProvider(faketest.New(calls(fc("c1", "probe", `{}`), fc("c2", "probe", `{}`)), text("done"))))
		res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
		if err != nil {
			t.Fatal(err)
		}
		ids := []string{p.infos[0].CallID, p.infos[1].CallID}
		slices.Sort(ids)
		if !slices.Equal(ids, []string{"c1", "c2"}) || p.infos[0].RunID != res.RunID || p.infos[1].RunID != res.RunID {
			t.Errorf("infos = %+v", p.infos)
		}
	})
	t.Run("key across a resume", func(t *testing.T) {
		p := &probe{}
		ag := mustAgent(t, "a", agent.WithModel("m"),
			agent.WithTools(p.tool(t, "risky", tool.WithNeedsApproval(tool.RequireApproval()))))
		r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{}`))})))
		ie := pausedRun(t, r, ag)
		_ = ie.State.Approve("c1")
		data := mustJSON(t, ie.State)
		for range 2 {
			if _, err := claimRunner(t, nil).Resume(context.Background(), ag, loadState(t, data)); err != nil {
				t.Fatal(err)
			}
		}
		want := string(ie.State.RunID()) + "::c1"
		if k := p.keys(); !slices.Equal(k, []string{want, want}) {
			t.Errorf("keys = %v, want %q twice", k, want)
		}
	})
}

func TestCallInformationInNestedExecutions(t *testing.T) {
	p := &probe{}
	child := mustAgent(t, "c", agent.WithModel("c"), agent.WithTools(p.tool(t, "probe")))
	root := mustAgent(t, "root", agent.WithModel("r"), agent.WithTools(p.tool(t, "probe")),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
	var hookInfos []runinfo.ExecutionInfo
	var mu sync.Mutex
	h := hooks.Hooks{OnToolStart: func(_ context.Context, i hooks.ToolStartInfo) error {
		mu.Lock()
		hookInfos = append(hookInfos, i.ExecutionInfo)
		mu.Unlock()
		return nil
	}}
	fake := routedProvider(map[string][]faketest.Response{
		// Two sibling AgentTool calls and a root call, all reusing call ID x1
		// inside.
		"r": {calls(atcall("a1", "ask", "one"), atcall("a2", "ask", "two"), fc("x1", "probe", `{}`)), text("end")},
		"c": {calls(fc("x1", "probe", `{}`)), text("c1"), calls(fc("x1", "probe", `{}`)), text("c2")},
	})
	res, err := mustRunner(t, WithProvider(fake), WithRunHooks(h)).Run(context.Background(), root, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	keys := p.keys()
	want := []string{
		string(res.RunID) + ":" + string(childExecutionID("", "a1")) + ":x1",
		string(res.RunID) + ":" + string(childExecutionID("", "a2")) + ":x1",
		string(res.RunID) + "::x1",
	}
	if !slices.Equal(keys, want) {
		t.Errorf("keys = %v\nwant   %v", keys, want)
	}
	for _, i := range hookInfos {
		if i.RunID != res.RunID {
			t.Errorf("hook RunID = %q, want %q", i.RunID, res.RunID)
		}
		if i.Depth == 1 && i.ExecutionID != childExecutionID("", i.ParentCallID) {
			t.Errorf("nested hook ExecutionID = %q for parent call %q", i.ExecutionID, i.ParentCallID)
		}
		if i.Depth == 0 && i.ExecutionID != "" {
			t.Errorf("root hook ExecutionID = %q", i.ExecutionID)
		}
	}
}

func TestCallInformationDoesNotCrossRuns(t *testing.T) {
	inner := &probe{}
	innerAgent := mustAgent(t, "in", agent.WithModel("m"), agent.WithTools(inner.tool(t, "probe")))
	var innerRunID runinfo.RunID
	var hookSaw bool
	h := hooks.Hooks{OnAgentStart: func(ctx context.Context, _ hooks.AgentStartInfo) error {
		_, hookSaw = tool.CallInfoFromContext(ctx)
		return nil
	}}
	outer := &probe{inner: func(ctx context.Context) error {
		r := mustRunner(t, WithProvider(faketest.New(calls(fc("i1", "probe", `{}`)), text("in"))), WithRunHooks(h))
		res, err := r.Run(ctx, innerAgent, items.UserMessage("q"))
		if err != nil {
			return err
		}
		innerRunID = res.RunID
		return nil
	}}
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(outer.tool(t, "outer")))
	res, err := mustRunner(t, WithProvider(faketest.New(calls(fc("o1", "outer", `{}`)), text("done")))).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	if hookSaw {
		t.Error("an inner Run's hook read the outer call's information")
	}
	in := inner.infos[0]
	if in.RunID != innerRunID || in.RunID == res.RunID || in.CallID != "i1" {
		t.Errorf("inner info = %+v, outer Run %q", in, res.RunID)
	}
}

func TestReusedCallIDAfterAgentToolRunsAgain(t *testing.T) {
	p := &probe{}
	child := mustAgent(t, "c", agent.WithModel("c"), agent.WithTools(p.tool(t, "probe")))
	root := mustAgent(t, "root", agent.WithModel("r"),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"),
			agent.WithAgentToolNeedsApproval(tool.RequireApproval()))))
	pr := mustRunner(t, WithProvider(routedProvider(map[string][]faketest.Response{"r": {calls(atcall("a1", "ask", "q"))}})))
	ie := pausedRun(t, pr, root)
	_ = ie.State.Approve("a1")
	data := mustJSON(t, ie.State)
	// Two copies run the AgentTool; its model reuses call ID x1 with
	// different arguments, and the key is the same.
	for _, args := range []string{`{"order":123}`, `{"order":456}`} {
		fake := routedProvider(map[string][]faketest.Response{
			"r": {text("end")},
			"c": {calls(fc("x1", "probe", args)), text("c")},
		})
		if _, err := mustRunner(t, WithProvider(fake)).Resume(context.Background(), root, loadState(t, data)); err != nil {
			t.Fatal(err)
		}
	}
	k := p.keys()
	if len(k) != 2 || k[0] != k[1] {
		t.Errorf("keys = %v, want the same key twice", k)
	}
	if want := string(ie.State.RunID()) + ":" + string(childExecutionID("", "a1")) + ":x1"; k[0] != want {
		t.Errorf("key = %q, want %q", k[0], want)
	}
}

func TestStableEncodingOfIdentities(t *testing.T) {
	// Golden values of the documented derivation.
	e := childExecutionID("", "call_1")
	if e != "619ef39a0d009b13ac2544f00fd6f03e" {
		t.Errorf("childExecutionID(\"\", call_1) = %q", e)
	}
	if got := childExecutionID(e, "call:2"); got != "d25301acf14744b2ecc45858d8f0ac54" {
		t.Errorf("nested derivation = %q", got)
	}
	c := tool.CallInfo{RunID: "0123456789abcdef0123456789abcdef", ExecutionID: e, CallID: "a:b"}
	if got := c.Key(); got != "0123456789abcdef0123456789abcdef:619ef39a0d009b13ac2544f00fd6f03e:a:b" {
		t.Errorf("key = %q", got)
	}
	// The fields are recoverable from the key, a colon in the call ID
	// included.
	k := c.Key()
	run, rest, _ := strings.Cut(k, ":")
	exec, call, _ := strings.Cut(rest, ":")
	if run != string(c.RunID) || exec != string(c.ExecutionID) || call != c.CallID {
		t.Errorf("parsed %q %q %q", run, exec, call)
	}
}

// TestOwnClaimErrorJoinsALaterCancellation checks that a context cancelled
// after the claim failed, but before the loop returns, is still reported
// next to the claim error.
func TestOwnClaimErrorJoinsALaterCancellation(t *testing.T) {
	r := loopRunner(t, 3)
	state := newRootRunState(mustAgent(t, "a", agent.WithModel("m")), "go", r.config)
	step, _ := scriptedSteps(contStep)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tools := func(context.Context, *runState, stepResult) (toolsOutcome, error) {
		err := claimRejected(errClaimed) // built while ctx is live
		cancel()
		return toolsOutcome{}, err
	}
	_, err := r.runLoop(ctx, state, step, tools)
	if !errors.Is(err, ErrResumeClaimRejected) || !errors.Is(err, errClaimed) || !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want the claim error and the cancellation", err)
	}
}

// TestForeignClaimErrorKeepsCancellationSemantics checks that an error that
// only wraps ErrResumeClaimRejected, such as one from a Resume a tool made
// itself, gets the usual cancellation handling.
func TestForeignClaimErrorKeepsCancellationSemantics(t *testing.T) {
	r := loopRunner(t, 3)
	state := newRootRunState(mustAgent(t, "a", agent.WithModel("m")), "go", r.config)
	step, _ := scriptedSteps(contStep)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tools := func(context.Context, *runState, stepResult) (toolsOutcome, error) {
		cancel()
		return toolsOutcome{}, fmt.Errorf("tool failed: %w", ErrResumeClaimRejected)
	}
	_, err := r.runLoop(ctx, state, step, tools)
	if !errors.Is(err, context.Canceled) || errors.Is(err, ErrResumeClaimRejected) {
		t.Fatalf("err = %v, want the cancellation alone", err)
	}
}

// resumeEntry resumes a fresh paused state through one entry point and
// reports the state, the Session (nil for plain entry points), and the
// error. stopEarly makes a streaming entry point stop after the first event.
type resumeEntry func(t *testing.T, ctx context.Context, r *Runner, ag *agent.Agent, stopEarly bool) (*RunState, session.Session, error)

func resumeEntries() map[string]resumeEntry {
	sessionState := func(t *testing.T, ag *agent.Agent) (session.Session, *RunState) {
		t.Helper()
		sess := session.NewMemory()
		r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
		_, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
		var ie *InterruptedError
		if !errors.As(err, &ie) {
			t.Fatal(err)
		}
		_ = ie.State.Approve("c1")
		return sess, ie.State
	}
	drain := func(s *RunStream, err error, stopEarly bool) error {
		if err != nil {
			return err
		}
		for range s.Events() {
			if stopEarly {
				break
			}
		}
		_, err = s.Result()
		return err
	}
	return map[string]resumeEntry{
		"Resume": func(t *testing.T, ctx context.Context, r *Runner, ag *agent.Agent, _ bool) (*RunState, session.Session, error) {
			st := loadState(t, pausedData(t, ag))
			_, err := r.Resume(ctx, ag, st)
			return st, nil, err
		},
		"ResumeStreamed": func(t *testing.T, ctx context.Context, r *Runner, ag *agent.Agent, stopEarly bool) (*RunState, session.Session, error) {
			st := loadState(t, pausedData(t, ag))
			s, err := r.ResumeStreamed(ctx, ag, st)
			return st, nil, drain(s, err, stopEarly)
		},
		"ResumeWithSession": func(t *testing.T, ctx context.Context, r *Runner, ag *agent.Agent, _ bool) (*RunState, session.Session, error) {
			sess, st := sessionState(t, ag)
			_, err := r.Resume(ctx, ag, st, WithSession(sess))
			return st, sess, err
		},
		"ResumeStreamedWithSession": func(t *testing.T, ctx context.Context, r *Runner, ag *agent.Agent, stopEarly bool) (*RunState, session.Session, error) {
			sess, st := sessionState(t, ag)
			s, err := r.ResumeStreamed(ctx, ag, st, WithSession(sess))
			return st, sess, drain(s, err, stopEarly)
		},
	}
}

// wantSessionUntouched fails if sess (when not nil) was written to.
func wantSessionUntouched(t *testing.T, sess session.Session) {
	t.Helper()
	if sess == nil {
		return
	}
	if h, err := sess.Load(context.Background()); err != nil || len(h.Items) != 0 || h.Version != 0 {
		t.Errorf("session = %+v, %v; want it untouched", h, err)
	}
}

func TestClaimFailuresInEveryResumeEntryPoint(t *testing.T) {
	for name, resume := range resumeEntries() {
		t.Run(name+"/claim rejected", func(t *testing.T) {
			rec := &recorder{}
			ag := riskyAgent(t, rec)
			claim := func(context.Context, ResumeClaim) error { return errClaimed }
			st, sess, err := resume(t, context.Background(), claimRunner(t, claim), ag, false)
			if !errors.Is(err, ErrResumeClaimRejected) || st.consumed || len(rec.get()) != 0 {
				t.Fatalf("err = %v, consumed = %v, ran = %v", err, st.consumed, rec.get())
			}
			wantSessionUntouched(t, sess)
		})
		t.Run(name+"/cancelled inside a successful claim", func(t *testing.T) {
			rec := &recorder{}
			ag := riskyAgent(t, rec)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			claim := func(context.Context, ResumeClaim) error { cancel(); return nil }
			st, sess, err := resume(t, ctx, claimRunner(t, claim), ag, false)
			if !errors.Is(err, context.Canceled) || errors.Is(err, ErrResumeClaimRejected) || !st.consumed || len(rec.get()) != 0 {
				t.Fatalf("err = %v, consumed = %v, ran = %v", err, st.consumed, rec.get())
			}
			wantSessionUntouched(t, sess)
		})
	}
	for _, name := range []string{"ResumeStreamed", "ResumeStreamedWithSession"} {
		t.Run(name+"/consumer stops at the first event", func(t *testing.T) {
			rec := &recorder{}
			store := &claimStore{}
			_, sess, _ := resumeEntries()[name](t, context.Background(), claimRunner(t, store.claim), riskyAgent(t, rec), true)
			if store.count() != 0 || len(rec.get()) != 0 {
				t.Fatalf("claims = %d, ran = %v", store.count(), rec.get())
			}
			wantSessionUntouched(t, sess)
		})
	}
}

func TestSessionConflictBeforeTheClaimWhenStreamed(t *testing.T) {
	rec := &recorder{}
	ag := riskyAgent(t, rec)
	sess := session.NewMemory()
	pr := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
	_, err := pr.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatal(err)
	}
	_ = ie.State.Approve("c1")
	if _, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemUser, Text: "other"}}); err != nil {
		t.Fatal(err)
	}
	store := &claimStore{}
	s, err := claimRunner(t, store.claim).ResumeStreamed(context.Background(), ag, ie.State, WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	for range s.Events() {
	}
	if _, err := s.Result(); !errors.Is(err, session.ErrConflict) || ie.State.consumed || store.count() != 0 || len(rec.get()) != 0 {
		t.Fatalf("err = %v, consumed = %v, claims = %d, ran = %v", err, ie.State.consumed, store.count(), rec.get())
	}
}

func TestParentExecutionIDInHooks(t *testing.T) {
	leaf := mustAgent(t, "leaf", agent.WithModel("l"))
	mid := mustAgent(t, "mid", agent.WithModel("m"),
		agent.WithAgentTools(mustAgentTool(t, leaf, agent.WithAgentToolName("ask_leaf"))))
	root := mustAgent(t, "root", agent.WithModel("r"),
		agent.WithAgentTools(mustAgentTool(t, mid, agent.WithAgentToolName("ask_mid"))))
	var infos []runinfo.ExecutionInfo
	h := hooks.Hooks{OnAgentStart: func(_ context.Context, i hooks.AgentStartInfo) error {
		infos = append(infos, i.ExecutionInfo)
		return nil
	}}
	fake := routedProvider(map[string][]faketest.Response{
		"r": {calls(atcall("a", "ask_mid", "go")), text("end")},
		"m": {calls(atcall("a", "ask_leaf", "go")), text("mid")},
		"l": {text("leaf")},
	})
	if _, err := mustRunner(t, WithProvider(fake), WithRunHooks(h)).Run(context.Background(), root, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	midID := childExecutionID("", "a")
	want := []runinfo.ExecutionInfo{
		{Agent: root.Info(), Depth: 0},
		{Agent: mid.Info(), Depth: 1, ParentCallID: "a", ExecutionID: midID},
		{Agent: leaf.Info(), Depth: 2, ParentCallID: "a", ExecutionID: childExecutionID(midID, "a"), ParentExecutionID: midID},
	}
	if len(infos) != len(want) {
		t.Fatalf("got %d activations, want %d", len(infos), len(want))
	}
	for i := range want {
		want[i].RunID = infos[0].RunID
		if infos[i] != want[i] {
			t.Errorf("activation %d: %+v, want %+v", i, infos[i], want[i])
		}
	}
}
