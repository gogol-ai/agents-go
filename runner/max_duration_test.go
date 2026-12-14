package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

func TestMaxDurationOption(t *testing.T) {
	fake := faketest.New()
	if r := mustRunner(t, WithProvider(fake)); r.config.MaxDuration != 0 {
		t.Errorf("default = %s, want unlimited", r.config.MaxDuration)
	}
	if r := mustRunner(t, WithProvider(fake), WithMaxDuration(time.Second)); r.config.MaxDuration != time.Second {
		t.Errorf("set = %s", r.config.MaxDuration)
	}
	for _, d := range []time.Duration{0, -time.Second} {
		if _, err := New(WithProvider(fake), WithMaxDuration(d)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: %v", d, err)
		}
	}
}

func TestMaxDurationStopsAModelCall(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(faketest.Response{WaitForCancel: true})
	start := time.Now()
	_, err := runWith(t, fake, a, "hi", WithMaxDuration(50*time.Millisecond))
	if !errors.Is(err, ErrDurationExceeded) || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want the limit and a deadline", err)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("took %s", d)
	}
}

func TestMaxDurationStopsATool(t *testing.T) {
	started := make(chan struct{}, 1)
	slow, err := tool.FunctionOf("slow", "d", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) {
			started <- struct{}{}
			<-ctx.Done()
			return "", ctx.Err()
		})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(slow))
	fake := faketest.New(calls(hcall("c1", "slow")), text("never"))
	_, err = runWith(t, fake, a, "hi", WithMaxDuration(50*time.Millisecond))
	if !errors.Is(err, ErrDurationExceeded) {
		t.Fatalf("err = %v", err)
	}
	if len(started) != 1 {
		t.Error("the tool never started")
	}
}

func TestMaxDurationStopsANestedExecution(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("p1", "ask_c", "q")), text("never")},
		"c": {{WaitForCancel: true}},
	})
	_, err := runWith(t, fake, f.p, "hi", WithMaxDuration(50*time.Millisecond), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if !errors.Is(err, ErrDurationExceeded) {
		t.Fatalf("err = %v: a nested Run must not absorb the limit", err)
	}
}

func TestMaxDurationIsNotTheCallersDeadline(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(faketest.Response{WaitForCancel: true})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	_, err := mustRunner(t, WithProvider(fake), WithMaxDuration(time.Minute)).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrDurationExceeded) {
		t.Fatalf("err = %v, want the caller's own deadline", err)
	}
	// Within the limit, nothing changes.
	res, err := runWith(t, faketest.New(text("ok")), a, "hi", WithMaxDuration(time.Minute))
	if err != nil || res.FinalOutput != "ok" {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

// fakeRunClock replaces the clock of the duration limit for the test and
// returns the function that advances it.
func fakeRunClock(t *testing.T) func(time.Duration) {
	t.Helper()
	var mu sync.Mutex
	now := time.Unix(1_700_000_000, 0)
	old := runClock
	runClock = func() time.Time { mu.Lock(); defer mu.Unlock(); return now }
	t.Cleanup(func() { runClock = old })
	return func(d time.Duration) { mu.Lock(); now = now.Add(d); mu.Unlock() }
}

func TestMaxDurationExcludesPauseAndSurvivesIt(t *testing.T) {
	advance := fakeRunClock(t)
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	provider := func(spend time.Duration, resps ...faketest.Response) *faketest.Provider {
		i := 0
		return faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
			advance(spend) // the model call takes this long
			r := resps[i]
			i++
			return r.Response, r.Err
		})
	}
	pauseRunner := mustRunner(t, WithMaxDuration(time.Second),
		WithProvider(provider(400*time.Millisecond, faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
	ie := pausedRun(t, pauseRunner, ag)
	_ = ie.State.Approve("c1")
	advance(10 * time.Hour) // waiting for the approval does not count

	data, err := json.Marshal(ie.State)
	if err != nil || !strings.Contains(string(data), `"elapsed_ns":400000000`) {
		t.Fatalf("state JSON %s (%v)", data, err)
	}
	load := func() *RunState {
		var st RunState
		if err := json.Unmarshal(data, &st); err != nil {
			t.Fatal(err)
		}
		return &st
	}

	// 400 ms spent, 500 ms more: the limit of one second holds.
	ok := mustRunner(t, WithMaxDuration(time.Second), WithProvider(provider(500*time.Millisecond, text("done"))))
	if res, err := ok.Resume(context.Background(), ag, load()); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	// A limit already spent fails before anything runs and keeps the state.
	st := load()
	tight := mustRunner(t, WithMaxDuration(300*time.Millisecond), WithProvider(provider(0, text("never"))))
	if _, err := tight.Resume(context.Background(), ag, st); !errors.Is(err, ErrDurationExceeded) || st.consumed {
		t.Fatalf("err = %v, consumed = %v", err, st.consumed)
	}
	if got := rec.get(); len(got) != 1 {
		t.Errorf("handler ran %d times, want only the first resume's", len(got))
	}
	// Negative time in a state is invalid.
	bad := strings.Replace(string(data), `"elapsed_ns":400000000`, `"elapsed_ns":-1`, 1)
	var neg RunState
	if err := json.Unmarshal([]byte(bad), &neg); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("negative elapsed: %v", err)
	}
}

// hangingSession's Load waits for its context.
type hangingSession struct {
	*session.Memory
	appended int
	hang     bool
}

func (h *hangingSession) Load(ctx context.Context) (session.History, error) {
	if h.hang {
		<-ctx.Done()
		return session.History{}, ctx.Err()
	}
	return h.Memory.Load(ctx)
}

func (h *hangingSession) Append(ctx context.Context, v session.Version, items []items.Item) (session.Version, error) {
	h.appended++
	return h.Memory.Append(ctx, v, items)
}

func isDuration(err error) bool {
	return errors.Is(err, ErrDurationExceeded) && errors.Is(err, context.DeadlineExceeded)
}

func TestMaxDurationExceededDuringFinalItemEvent(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	for _, withSession := range []bool{false, true} {
		sess := &hangingSession{Memory: session.NewMemory()}
		r := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithMaxDuration(100*time.Millisecond))
		var stream *RunStream
		var err error
		if withSession {
			stream, err = r.RunStreamed(context.Background(), a, items.UserMessage("hi"), WithSession(sess))
		} else {
			stream, err = r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
		}
		if err != nil {
			t.Fatal(err)
		}
		for ev := range stream.Events() {
			if ie, ok := ev.(ItemEvent); ok && ie.Name == ItemEventMessageOutput {
				time.Sleep(300 * time.Millisecond) // a slow consumer counts
			}
		}
		res, err := stream.Result()
		if !isDuration(err) || res != nil {
			t.Fatalf("session=%v: res=%v err=%v", withSession, res, err)
		}
		if sess.appended != 0 {
			t.Errorf("session=%v: a Run out of time committed", withSession)
		}
	}
}

func TestMaxDurationExpiresBeforeParentButToolReturnsAfterBoth(t *testing.T) {
	slow, err := tool.FunctionOf("slow", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { // ignores its context
			time.Sleep(300 * time.Millisecond)
			return "late", nil
		})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(slow))
	fake := faketest.New(calls(hcall("c1", "slow")), text("never"))
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	_, err = mustRunner(t, WithProvider(fake), WithMaxDuration(100*time.Millisecond)).Run(ctx, a, items.UserMessage("hi"))
	if !isDuration(err) {
		t.Fatalf("err = %v: the limit that expired first is the cause", err)
	}
}

func TestMaxDurationCoversSessionAndFirstEvent(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithMaxDuration(50*time.Millisecond))
	hang := &hangingSession{Memory: session.NewMemory(), hang: true}
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(hang)); !isDuration(err) {
		t.Fatalf("Load: %v", err)
	}
	stream, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"), WithSession(hang))
	if err != nil {
		t.Fatal(err)
	}
	for range stream.Events() {
	}
	if _, err := stream.Result(); !isDuration(err) {
		t.Fatalf("streamed Load: %v", err)
	}
	// The first event waits for a consumer that is slow.
	stream, err = r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for ev := range stream.Events() {
		if _, ok := ev.(AgentUpdatedEvent); ok {
			time.Sleep(200 * time.Millisecond)
		}
	}
	if _, err := stream.Result(); !isDuration(err) {
		t.Fatalf("first event: %v", err)
	}
}

func TestMaxDurationSpentLimitMatchesBothErrors(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{}`))})
	ie := pausedRun(t, mustRunner(t, WithProvider(fake)), ag)
	_ = ie.State.Approve("c1")
	data, _ := json.Marshal(ie.State)
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	doc["elapsed_ns"] = json.RawMessage("5000000000")
	spent, _ := json.Marshal(doc)
	var loaded RunState
	if err := json.Unmarshal(spent, &loaded); err != nil {
		t.Fatal(err)
	}
	tight := mustRunner(t, WithMaxDuration(time.Second), WithProvider(faketest.New(text("never"))))
	if _, err := tight.Resume(context.Background(), ag, &loaded); !isDuration(err) {
		t.Fatalf("restore: %v", err)
	}
}

func TestMaxDurationIsMeasuredWithoutALimit(t *testing.T) {
	advance := fakeRunClock(t)
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	slowFirst := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		advance(3 * time.Second)
		return callsResp(fc("c1", "risky", `{}`)), nil
	})
	ie := pausedRun(t, mustRunner(t, WithProvider(slowFirst)), ag) // unlimited
	_ = ie.State.Approve("c1")
	data, _ := json.Marshal(ie.State)
	if !strings.Contains(string(data), `"elapsed_ns":3000000000`) {
		t.Fatalf("an unlimited Run must still count its time: %s", data)
	}
	var st RunState
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	// 3 s are spent: a 2 s limit refuses, a 10 s limit leaves 7 s.
	if _, err := mustRunner(t, WithMaxDuration(2*time.Second), WithProvider(faketest.New(text("x")))).
		Resume(context.Background(), ag, &st); !isDuration(err) {
		t.Fatalf("err = %v", err)
	}
	var left time.Duration
	probe := faketest.NewFunc(func(ctx context.Context, _ model.Request) (model.Response, error) {
		dl, ok := ctx.Deadline()
		if !ok {
			t.Error("no deadline")
		}
		left = time.Until(dl)
		return faketest.TextResponse("done"), nil
	})
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	if _, err := mustRunner(t, WithMaxDuration(10*time.Second), WithProvider(probe)).
		Resume(context.Background(), ag, &st); err != nil {
		t.Fatal(err)
	}
	if left < 6*time.Second || left > 7*time.Second {
		t.Errorf("the model call had %s left, want about 7s", left)
	}
}

type appendHangingSession struct{ *session.Memory }

func (appendHangingSession) Append(ctx context.Context, _ session.Version, _ []items.Item) (session.Version, error) {
	<-ctx.Done()
	return 0, ctx.Err()
}

func TestMaxDurationExceededDuringSessionAppend(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithMaxDuration(50*time.Millisecond))
	_, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(appendHangingSession{session.NewMemory()}))
	var ce *SessionCommitError
	if !errors.As(err, &ce) || ce.Result == nil || !errors.Is(err, ErrSessionCommit) || !isDuration(err) {
		t.Fatalf("err = %v", err)
	}
}

func TestDurationSettlePreservesSuccessfulRunUsage(t *testing.T) {
	ctx, cancel := context.WithTimeoutCause(context.Background(), time.Nanosecond, errDurationCause)
	defer cancel()
	<-ctx.Done()
	d := &runDuration{limit: time.Second, ctx: ctx, cancel: cancel}
	res, err := d.settle(&agent.Result{Usage: model.Usage{InputTokens: 3, TotalTokens: 5}}, nil)
	if res != nil || !isDuration(err) {
		t.Fatalf("res=%v err=%v", res, err)
	}
	if u, ok := UsageFromError(err); !ok || u.TotalTokens != 5 {
		t.Fatalf("usage = %+v, %v", u, ok)
	}
}
