package runner

import (
	"context"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

func mustSessionStream(t *testing.T, r *Runner, s session.Session, a *agent.Agent, input string) *RunStream {
	t.Helper()
	st, err := r.RunStreamed(context.Background(), a, items.UserMessage(input), WithSession(s))
	if err != nil {
		t.Fatalf("RunStreamed+Session: %v", err)
	}
	return st
}

func TestStreamSessionContinuesConversation(t *testing.T) {
	f := faketest.NewStreaming(faketest.Stream{Response: faketest.TextResponse("first")}, faketest.TextStream("sec", "ond"))
	r := mustRunner(t, WithProvider(f))
	a := mustAgent(t, "A", agent.WithModel("m"))
	sess := session.NewMemory()
	if _, err := r.Run(context.Background(), a, items.UserMessage("one"), WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	st := mustSessionStream(t, r, sess, a, "two")
	var committedAtFinish string
	for ev := range st.Events() {
		if _, ok := ev.(RunFinishedEvent); ok {
			committedAtFinish = kinds(loadAll(t, sess).Items)
		}
	}
	if res, err := st.Result(); err != nil || res.FinalOutput != "second" {
		t.Fatalf("%v %v", res, err)
	}
	if got := kinds(f.Requests()[1].Items); got != "u:one a:first u:two" {
		t.Fatalf("streamed request = %s", got)
	}
	if committedAtFinish != "u:one a:first u:two a:second" {
		t.Fatalf("session at finished event = %q", committedAtFinish)
	}
}

func TestStreamSessionNothingCommittedBeforeFinish(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("a", "b"))
	sess := session.NewMemory()
	st := mustSessionStream(t, mustRunner(t, WithProvider(f)), sess, mustAgent(t, "A", agent.WithModel("m")), "q")
	for ev := range st.Events() {
		if e, ok := ev.(ItemEvent); ok && e.Name == ItemEventMessageOutput {
			if h := loadAll(t, sess); len(h.Items) != 0 {
				t.Fatal("items persisted before the run finished")
			}
		}
	}
	if h := loadAll(t, sess); h.Version != 1 || kinds(h.Items) != "u:q a:ab" {
		t.Fatalf("session = %s v%d", kinds(h.Items), h.Version)
	}
}

func TestStreamSessionCommitFailure(t *testing.T) {
	storeErr := errors.New("disk full")
	sess := newHookSession()
	sess.appendErr = storeErr
	f := faketest.NewStreaming(faketest.TextStream("answer"))
	st := mustSessionStream(t, mustRunner(t, WithProvider(f)), sess, mustAgent(t, "A", agent.WithModel("m")), "q")
	evs := collect(st)
	assertOrder(t, evs, "agent:A", "raw:answer", "item:message_output_created:answer", "finished:error")
	fin := evs[len(evs)-1].(RunFinishedEvent)
	var ce *SessionCommitError
	if fin.Result != nil || !errors.As(fin.Err, &ce) || !errors.Is(fin.Err, storeErr) || ce.Result.FinalOutput != "answer" ||
		kinds(ce.Items) != "u:q a:answer" {
		t.Fatalf("finished = %+v", fin)
	}
	if res, err := st.Result(); res != nil || err != fin.Err {
		t.Fatalf("Result = %v %v", res, err)
	}
}

func TestStreamSessionNoWriteOnIncompleteRuns(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	seed := func() (*session.Memory, session.Version) {
		s := session.NewMemory()
		v, _ := s.Append(context.Background(), 0, []items.Item{userItem("old"), assistantItem("reply")})
		return s, v
	}
	check := func(t *testing.T, s *session.Memory, v session.Version) {
		t.Helper()
		if h := loadAll(t, s); h.Version != v || kinds(h.Items) != "u:old a:reply" {
			t.Fatalf("session changed: %s v%d", kinds(h.Items), h.Version)
		}
	}

	t.Run("consumer stops after deltas", func(t *testing.T) {
		s, v := seed()
		st := mustSessionStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(faketest.TextStream("a", "b")))), s, a, "q")
		for ev := range st.Events() {
			if _, ok := ev.(RawModelEvent); ok {
				break
			}
		}
		if _, err := st.Result(); !errors.Is(err, ErrStreamClosed) {
			t.Fatalf("err = %v", err)
		}
		check(t, s, v)
	})
	t.Run("consumer stops at final item", func(t *testing.T) {
		s, v := seed()
		st := mustSessionStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(faketest.TextStream("a")))), s, a, "q")
		for ev := range st.Events() {
			if _, ok := ev.(ItemEvent); ok {
				break
			}
		}
		check(t, s, v)
	})
	t.Run("cancellation", func(t *testing.T) {
		s, v := seed()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("a"), WaitForCancel: true})
		st, _ := mustRunner(t, WithProvider(f)).RunStreamed(ctx, a, items.UserMessage("q"), WithSession(s))
		for ev := range st.Events() {
			if _, ok := ev.(RawModelEvent); ok {
				cancel()
			}
		}
		if _, err := st.Result(); !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v", err)
		}
		check(t, s, v)
	})
	t.Run("provider failure", func(t *testing.T) {
		s, v := seed()
		f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("a"), Err: errors.New("x")})
		st := mustSessionStream(t, mustRunner(t, WithProvider(f)), s, a, "q")
		collect(st)
		check(t, s, v)
	})
}

func TestStreamSessionLoadFailure(t *testing.T) {
	sess := newHookSession()
	sess.loadErr = errors.New("db down")
	f := faketest.NewStreaming(faketest.TextStream("x"))
	st := mustSessionStream(t, mustRunner(t, WithProvider(f)), sess, mustAgent(t, "A", agent.WithModel("m")), "q")
	assertOrder(t, collect(st), "finished:error")
	if _, err := st.Result(); !errors.Is(err, ErrSessionLoad) {
		t.Fatalf("err = %v", err)
	}
	if g, s, _ := f.Counts(); g+s != 0 {
		t.Fatal("model invoked after load failure")
	}
}

func TestStreamSessionValidation(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.NewStreaming()))
	if _, err := r.RunStreamed(context.Background(), mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("q"), WithSession((*session.Memory)(nil))); !errors.Is(err, ErrInvalidRunOption) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamSessionConflictWithNonStreamingRun(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("streamed"), faketest.Stream{Response: faketest.TextResponse("plain")})
	r := mustRunner(t, WithProvider(f))
	a := mustAgent(t, "A", agent.WithModel("m"))
	sess := session.NewMemory()
	st := mustSessionStream(t, r, sess, a, "s")
	interleaved := false
	for ev := range st.Events() {
		if _, ok := ev.(RawModelEvent); ok && !interleaved {
			interleaved = true
			// The streaming Run has loaded version 0 and is paused here.
			if _, err := r.Run(context.Background(), a, items.UserMessage("p"), WithSession(sess)); err != nil {
				t.Fatal(err)
			}
		}
	}
	_, err := st.Result()
	if !errors.Is(err, session.ErrConflict) || !errors.Is(err, ErrSessionCommit) {
		t.Fatalf("err = %v", err)
	}
	if got := kinds(loadAll(t, sess).Items); got != "u:p a:plain" {
		t.Fatalf("session = %s", got)
	}
}
