package runner

import (
	"context"
	"errors"
	"math"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

func usage(in, out int64) *model.Usage { return &model.Usage{InputTokens: in, OutputTokens: out} }

func withUsage(r faketest.Response, in, out int64) faketest.Response {
	r.Response = faketest.WithUsage(r.Response, in, out)
	return r
}

// --- 4.1 value ---

// --- 4.2 invalid usage ---

func TestNegativeUsageFailsBeforeToolsAndHooks(t *testing.T) {
	var n atomic.Int32
	var ends int
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	bad := calls(hcall("c1", "t"))
	bad.Response.Usage = &model.Usage{InputTokens: 5, OutputTokens: -1}
	fake := faketest.New(bad, text("never"))
	res, err := runWith(t, fake, a, "hi",
		WithRunHooks(hooks.Hooks{OnLLMEnd: func(context.Context, hooks.LLMEndInfo) error { ends++; return nil }}))
	if res != nil || !errors.Is(err, model.ErrInvalidResponse) {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if n.Load() != 0 || ends != 0 || fake.Calls() != 1 {
		t.Fatalf("tool ran %d times, model-end fired %d times, calls = %d", n.Load(), ends, fake.Calls())
	}
}

// --- 4.3 result ---

func TestRunResultUsage(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))

	t.Run("several turns", func(t *testing.T) {
		fake := faketest.New(
			withUsage(calls(hcall("c1", "t")), 10, 5), withUsage(calls(hcall("c2", "t")), 10, 5), withUsage(text("done"), 10, 5))
		res, err := runWith(t, fake, a, "hi")
		if err != nil || res.Usage != (model.Usage{InputTokens: 30, OutputTokens: 15, TotalTokens: 45}) {
			t.Fatalf("usage = %+v, err = %v", res, err)
		}
	})
	t.Run("not reported", func(t *testing.T) {
		res, err := runWith(t, faketest.New(calls(hcall("c1", "t")), text("done")), a, "hi")
		if err != nil || res.Usage != (model.Usage{}) {
			t.Fatalf("usage = %+v, err = %v", res, err)
		}
	})
	t.Run("mixed", func(t *testing.T) {
		res, err := runWith(t, faketest.New(calls(hcall("c1", "t")), withUsage(text("done"), 7, 3)), a, "hi")
		if err != nil || res.Usage != (model.Usage{InputTokens: 7, OutputTokens: 3, TotalTokens: 10}) {
			t.Fatalf("usage = %+v, err = %v", res, err)
		}
	})
	t.Run("reported total and details", func(t *testing.T) {
		r := text("done")
		r.Response.Usage = &model.Usage{InputTokens: 100, OutputTokens: 20, TotalTokens: 130, CachedInputTokens: 80, ReasoningTokens: 12}
		res, err := runWith(t, faketest.New(r), a, "hi")
		if err != nil || res.Usage != *r.Response.Usage {
			t.Fatalf("usage = %+v, err = %v", res, err)
		}
	})
	t.Run("large usage never limits", func(t *testing.T) {
		big := text("done")
		big.Response.Usage = &model.Usage{InputTokens: math.MaxInt64, OutputTokens: math.MaxInt64}
		res, err := runWith(t, faketest.New(withUsage(calls(hcall("c1", "t")), 1, 1), big), a, "hi")
		if err != nil || res.Usage.TotalTokens != math.MaxInt64 {
			t.Fatalf("usage = %+v, err = %v", res, err)
		}
	})
}

func TestUsageAcrossHandoff(t *testing.T) {
	var an, bn atomic.Int32
	a, _ := pair(t, &an, &bn)
	fake := faketest.New(withUsage(calls(hcall("h1", "transfer_to_b")), 11, 1), withUsage(text("done"), 22, 2))
	res, err := runWith(t, fake, a, "hi")
	if err != nil || res.Usage != (model.Usage{InputTokens: 33, OutputTokens: 3, TotalTokens: 36}) {
		t.Fatalf("usage = %+v, err = %v", res, err)
	}
}

// --- 4.4 nested executions ---

func TestUsageAcrossNestedExecutions(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {withUsage(calls(atcall("p1", "ask_c", "q")), 60, 10), withUsage(text("done"), 25, 5)},
		"c": {withUsage(calls(hcall("c1", "c_tool")), 20, 5), withUsage(text("answer"), 10, 5)},
	})
	res, err := runWith(t, fake, f.p, "hi")
	if err != nil || res.Usage != (model.Usage{InputTokens: 115, OutputTokens: 25, TotalTokens: 140}) {
		t.Fatalf("usage = %+v, err = %v", res, err)
	}
}

func TestUsageAtDepthTwo(t *testing.T) {
	g := mustAgent(t, "G", agent.WithModel("g"))
	c := mustAgent(t, "C", agent.WithModel("c"), agent.WithAgentTools(mustAgentTool(t, g, agent.WithAgentToolName("ask_g"))))
	p := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, c, agent.WithAgentToolName("ask_c"))))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {withUsage(calls(atcall("p1", "ask_c", "q")), 1, 0), withUsage(text("done"), 1, 0)},
		"c": {withUsage(calls(atcall("c1", "ask_g", "q")), 10, 0), withUsage(text("mid"), 10, 0)},
		"g": {withUsage(text("leaf"), 100, 0)},
	})
	res, err := runWith(t, fake, p, "hi")
	if err != nil || res.Usage.InputTokens != 122 || res.Usage.TotalTokens != 122 {
		t.Fatalf("usage = %+v, err = %v", res, err)
	}
}

func TestUsageOfAbsorbedNestedFailureCounts(t *testing.T) {
	var cn atomic.Int32
	c := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(countingTool(t, "c_tool", &cn)))
	p := mustAgent(t, "P", agent.WithModel("p"),
		agent.WithAgentTools(mustAgentTool(t, c, agent.WithAgentToolName("ask_c"), agent.WithAgentToolMaxTurns(2))))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {withUsage(calls(atcall("p1", "ask_c", "q")), 1, 1), withUsage(text("recovered"), 1, 1)},
		// The child never finishes: its local limit of two turns is
		// reported to P as a generic error result.
		"c": {withUsage(calls(hcall("c1", "c_tool")), 50, 0), withUsage(calls(hcall("c2", "c_tool")), 50, 0)},
	})
	res, err := runWith(t, fake, p, "hi", WithMaxTotalTurns(10))
	if err != nil || res.FinalOutput != "recovered" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if res.Usage != (model.Usage{InputTokens: 102, OutputTokens: 2, TotalTokens: 104}) {
		t.Fatalf("usage = %+v", res.Usage)
	}
}

// --- 4.5 entry points ---

func TestUsageSameWhenStreaming(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	script := func() []faketest.Stream {
		first := faketest.CallsStream(hcall("c1", "t"))
		first.Response.Usage = usage(40, 4)
		second := faketest.TextStream("do", "ne")
		second.Response.Usage = &model.Usage{InputTokens: 60, OutputTokens: 6, TotalTokens: 70, ReasoningTokens: 2}
		return []faketest.Stream{first, second}
	}
	plain, err := mustRunner(t, WithProvider(faketest.NewStreaming(script()...))).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	stream := mustStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(script()...))), a, "hi")
	evs := collect(stream)
	streamed, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	want := model.Usage{InputTokens: 100, OutputTokens: 10, TotalTokens: 114, ReasoningTokens: 2}
	if plain.Usage != want || streamed.Usage != want {
		t.Fatalf("plain = %+v, streamed = %+v", plain.Usage, streamed.Usage)
	}
	fin, ok := evs[len(evs)-1].(RunFinishedEvent)
	if !ok || fin.Result.Usage != want {
		t.Fatalf("finished event = %+v", evs[len(evs)-1])
	}
	for _, ev := range evs {
		if raw, ok := ev.(RawModelEvent); ok && raw.Event.Kind != model.StreamCompleted && raw.Event.Response != nil {
			t.Fatalf("delta carries a response: %+v", raw)
		}
	}
}

func TestUsageIsPerRunWithSession(t *testing.T) {
	s := session.NewMemory()
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(faketest.New(withUsage(text("one"), 100, 10), withUsage(text("two"), 7, 3))))
	first, err := runSession(t, r, s, a, "hi")
	if err != nil || first.Usage.TotalTokens != 110 {
		t.Fatalf("first = %+v, err = %v", first, err)
	}
	second, err := runSession(t, r, s, a, "again")
	if err != nil || second.Usage != (model.Usage{InputTokens: 7, OutputTokens: 3, TotalTokens: 10}) {
		t.Fatalf("second = %+v, err = %v", second, err)
	}
	if got := kinds(loadAll(t, s).Items); got != "u:hi a:one u:again a:two" {
		t.Fatalf("session = %s", got)
	}
}

func TestUsageInSessionCommitError(t *testing.T) {
	s := newHookSession()
	s.appendErr = errors.New("disk full")
	r := mustRunner(t, WithProvider(faketest.New(withUsage(text("answer"), 12, 8))))
	_, err := runSession(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "hi")
	var ce *SessionCommitError
	if !errors.As(err, &ce) || ce.Result == nil || ce.Result.Usage != (model.Usage{InputTokens: 12, OutputTokens: 8, TotalTokens: 20}) {
		t.Fatalf("commit error = %+v (%v)", ce, err)
	}
}

// --- 4.6 hooks ---

func TestLLMEndHookSeesUsageOfFailedRun(t *testing.T) {
	boom := errors.New("boom")
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "", boom)))
	var seen []model.Usage
	hooks := hooks.Hooks{OnLLMEnd: func(_ context.Context, info hooks.LLMEndInfo) error {
		if info.Response.Usage != nil {
			seen = append(seen, *info.Response.Usage)
		}
		return nil
	}}
	res, err := runWith(t, faketest.New(withUsage(calls(hcall("c1", "t")), 30, 3)), a, "hi", WithRunHooks(hooks))
	if res != nil || !errors.Is(err, boom) {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if len(seen) != 1 || seen[0] != (model.Usage{InputTokens: 30, OutputTokens: 3}) {
		t.Fatalf("hook saw %+v", seen)
	}
}

func TestLLMEndHookUsageIsACopy(t *testing.T) {
	hooks := hooks.Hooks{OnLLMEnd: func(_ context.Context, info hooks.LLMEndInfo) error {
		info.Response.Usage.InputTokens = 1_000_000
		return nil
	}}
	r := withUsage(text("done"), 5, 5)
	res, err := runWith(t, faketest.New(r), mustAgent(t, "a", agent.WithModel("m")), "hi", WithRunHooks(hooks))
	if err != nil || res.Usage != (model.Usage{InputTokens: 5, OutputTokens: 5, TotalTokens: 10}) {
		t.Fatalf("usage = %+v, err = %v", res, err)
	}
	if r.Response.Usage.InputTokens != 5 {
		t.Fatal("hook changed the provider's response")
	}
}
