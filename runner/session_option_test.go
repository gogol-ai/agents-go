package runner

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// modelEchoProvider answers with the model name and the last item's text, so a
// response shows which call and which options produced it.
func modelEchoProvider() *faketest.Provider {
	return faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		return faketest.TextResponse(req.Model + ":" + req.Items[len(req.Items)-1].Text), nil
	})
}

// A Session-backed call leaves nothing behind: the next call of the same
// Runner without WithSession neither loads nor writes the Session, and sends
// only its own message.
func TestWithSessionDoesNotStick(t *testing.T) {
	fake := modelEchoProvider()
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	ctx := context.Background()
	sess := newHookSession()
	if _, err := r.Run(ctx, a, items.UserMessage("one"), WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	loads, appends := sess.loads.Load(), sess.appends.Load()
	res, err := r.Run(ctx, a, items.UserMessage("two"))
	if err != nil {
		t.Fatal(err)
	}
	if sess.loads.Load() != loads || sess.appends.Load() != appends {
		t.Fatalf("session used by a call without it: loads %d->%d appends %d->%d",
			loads, sess.loads.Load(), appends, sess.appends.Load())
	}
	if got := kinds(fake.Requests()[1].Items); got != "u:two" {
		t.Fatalf("second request = %s", got)
	}
	if res.FinalOutput != "m:two" {
		t.Fatalf("final output = %q", res.FinalOutput)
	}
}

// Concurrent calls of one Runner with different Sessions and different
// other options stay apart: each Session holds only its own conversation,
// answered with its own model override.
func TestWithSessionConcurrentCalls(t *testing.T) {
	r := mustRunner(t, WithProvider(modelEchoProvider()))
	a := mustAgent(t, "a", agent.WithModel("m"))
	ctx := context.Background()
	const n = 8
	sessions := make([]*session.Memory, n)
	var wg sync.WaitGroup
	errs := make(chan error, n)
	for i := range n {
		sessions[i] = session.NewMemory()
		wg.Add(1)
		go func() {
			defer wg.Done()
			opts := []RunOption{WithSession(sessions[i])}
			if i%2 == 0 {
				opts = append(opts, OverrideModel(fmt.Sprintf("m%d", i)))
			}
			_, err := r.Run(ctx, a, items.UserMessage(fmt.Sprintf("q%d", i)), opts...)
			errs <- err
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	for i, s := range sessions {
		h, err := s.Load(ctx)
		if err != nil {
			t.Fatal(err)
		}
		modelName := "m"
		if i%2 == 0 {
			modelName = fmt.Sprintf("m%d", i)
		}
		want := fmt.Sprintf("q%d|%s:q%d", i, modelName, i)
		if len(h.Items) != 2 || h.Items[0].Text+"|"+h.Items[1].Text != want {
			t.Fatalf("session %d holds %d item(s): %+v, want %s", i, len(h.Items), h.Items, want)
		}
	}
}

// WithSession is not recorded in a paused state: a Session-backed state
// resumed without it, or a plain state resumed with it, fails before any I/O
// and stays resumable with the matching call.
func TestWithSessionMustMatchPausedState(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	ctx := context.Background()
	call := faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))}
	done := faketest.Response{Response: faketest.TextResponse("done")}

	r := mustRunner(t, WithProvider(faketest.New(call, done)))
	sess := &loadHookSession{Session: session.NewMemory()}
	st := pausedOnSession(t, r, sess, ag)
	_ = st.Approve("c1")
	sess.loads = 0
	for name, resume := range map[string]func() error{
		"Resume":         func() error { _, err := r.Resume(ctx, ag, st); return err },
		"ResumeStreamed": func() error { _, err := r.ResumeStreamed(ctx, ag, st); return err },
	} {
		if err := resume(); !errors.Is(err, ErrInvalidRunState) || sess.loads != 0 {
			t.Fatalf("%s without WithSession: err = %v, loads = %d", name, err, sess.loads)
		}
	}
	if _, err := r.Resume(ctx, ag, st, WithSession(sess)); err != nil {
		t.Fatalf("matching resume: %v", err)
	}

	plain := mustRunner(t, WithProvider(faketest.New(call, done)))
	ie := pausedRun(t, plain, ag)
	_ = ie.State.Approve("c1")
	other := &loadHookSession{Session: session.NewMemory()}
	if _, err := plain.Resume(ctx, ag, ie.State, WithSession(other)); !errors.Is(err, ErrInvalidRunState) || other.loads != 0 {
		t.Fatalf("plain state with WithSession: err = %v, loads = %d", err, other.loads)
	}
	if _, err := plain.Resume(ctx, ag, ie.State); err != nil {
		t.Fatalf("matching plain resume: %v", err)
	}
}
