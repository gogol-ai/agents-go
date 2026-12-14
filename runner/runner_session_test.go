package runner

import (
	"context"
	"errors"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// hookSession wraps a session.Memory with failure injection and counters.
type hookSession struct {
	*session.Memory
	loadErr   error
	appendErr error
	onAppend  func()
	loads     atomic.Int32
	appends   atomic.Int32
}

func newHookSession() *hookSession { return &hookSession{Memory: session.NewMemory()} }

func (h *hookSession) Load(ctx context.Context) (session.History, error) {
	h.loads.Add(1)
	if h.loadErr != nil {
		return session.History{}, h.loadErr
	}
	return h.Memory.Load(ctx)
}

func (h *hookSession) Append(ctx context.Context, v session.Version, list []items.Item) (session.Version, error) {
	h.appends.Add(1)
	if h.onAppend != nil {
		h.onAppend()
	}
	if h.appendErr != nil {
		return 0, h.appendErr
	}
	return h.Memory.Append(ctx, v, list)
}

func loadAll(t *testing.T, s session.Session) session.History {
	t.Helper()
	h, err := s.Load(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return h
}

// kinds renders items compactly: u:text, a:text, c:id, r:id.
func kinds(list []items.Item) string {
	parts := make([]string, len(list))
	for i, it := range list {
		switch it.Kind {
		case items.ItemUser:
			parts[i] = "u:" + it.Text
		case items.ItemAssistant:
			parts[i] = "a:" + it.Text
		case items.ItemToolCall:
			parts[i] = "c:" + it.ToolCall.ID
		case items.ItemToolResult:
			parts[i] = "r:" + it.ToolResult.CallID
		case items.ItemReasoning:
			parts[i] = "rs:" + it.ID
		case items.ItemRefusal:
			parts[i] = "rf:" + it.Text
		case items.ItemProvider:
			parts[i] = "p:" + it.Provider.Type
		}
	}
	return strings.Join(parts, " ")
}

func runSession(t *testing.T, r *Runner, s session.Session, a *agent.Agent, input string) (*agent.Result, error) {
	t.Helper()
	return r.Run(context.Background(), a, items.UserMessage(input), WithSession(s))
}

// --- 3.1 root state ---

func TestNewSessionRootRunState(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	loaded := []items.Item{userItem("q"), callItem("c1", "t", `{}`), resultItem("c1", "1"), assistantItem("x")}
	reg, err := validateSessionHistory(loaded)
	if err != nil {
		t.Fatal(err)
	}
	s := newRootRunState(a, "next", RunConfig{MaxTurns: 3, MaxTotalTurns: 3, MaxToolCalls: 5, MaxAgentToolDepth: 2})
	base := s.prependHistory(loaded, reg)
	if base != 4 || kinds(s.items) != "u:q c:c1 r:c1 a:x u:next" {
		t.Fatalf("base %d items %s", base, kinds(s.items))
	}
	if s.budget == nil || s.budget.turns != 0 || s.budget.toolCalls != 0 || s.turn != 0 || s.maxTurns != 3 {
		t.Fatalf("budget not fresh: %+v turn %d", s.budget, s.turn)
	}
	if err := s.checkCall(call("c1", "t", `{}`)); !errors.Is(err, ErrDuplicateToolCall) {
		t.Fatalf("reused loaded ID: %v", err)
	}
	if err := s.checkCall(call("c2", "t", `{}`)); err != nil {
		t.Fatalf("fresh ID: %v", err)
	}
}

// --- continuation and isolation ---

func TestRunWithSessionContinuesConversation(t *testing.T) {
	fake := faketest.New(resp(faketest.TextResponse("hello")), resp(faketest.TextResponse("again")))
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	s := session.NewMemory()

	res, err := runSession(t, r, s, a, "hi")
	if err != nil || res.FinalOutput != "hello" {
		t.Fatalf("run 1: %+v %v", res, err)
	}
	res, err = runSession(t, r, s, a, "more")
	if err != nil || res.FinalOutput != "again" {
		t.Fatalf("run 2: %+v %v", res, err)
	}
	reqs := fake.Requests()
	if got := kinds(reqs[1].Items); got != "u:hi a:hello u:more" {
		t.Fatalf("second request = %s", got)
	}
	h := loadAll(t, s)
	if got := kinds(h.Items); got != "u:hi a:hello u:more a:again" || h.Version != 2 {
		t.Fatalf("session = %s v%d", got, h.Version)
	}
}

func TestRunWithSessionSeparateSessions(t *testing.T) {
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		return faketest.TextResponse("echo:" + req.Items[len(req.Items)-1].Text), nil
	})
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	s1, s2 := session.NewMemory(), session.NewMemory()
	for _, step := range []struct {
		s  session.Session
		in string
	}{{s1, "one"}, {s2, "two"}, {s1, "three"}} {
		if _, err := runSession(t, r, step.s, a, step.in); err != nil {
			t.Fatal(err)
		}
	}
	if got := kinds(loadAll(t, s1).Items); got != "u:one a:echo:one u:three a:echo:three" {
		t.Fatalf("s1 = %s", got)
	}
	if got := kinds(loadAll(t, s2).Items); got != "u:two a:echo:two" {
		t.Fatalf("s2 = %s", got)
	}
	if got := kinds(fake.Requests()[1].Items); got != "u:two" {
		t.Fatalf("s2 request leaked history: %s", got)
	}
}

func TestRunWithSessionNilSession(t *testing.T) {
	fake := faketest.New()
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	for _, s := range []session.Session{nil, (*session.Memory)(nil)} {
		if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(s)); !errors.Is(err, ErrInvalidRunOption) {
			t.Fatalf("session %#v: err = %v", s, err)
		}
	}
	if fake.Calls() != 0 {
		t.Fatal("provider called")
	}
}

func TestRunWithSessionInvalidGraphSkipsSession(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(agent.NewRef("ghost"))))
	s := newHookSession()
	r := mustRunner(t, WithProvider(faketest.New()))
	if _, err := runSession(t, r, s, a, "hi"); !errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("err = %v", err)
	}
	if s.loads.Load() != 0 || s.appends.Load() != 0 {
		t.Fatalf("session touched: loads %d appends %d", s.loads.Load(), s.appends.Load())
	}
	//lint:ignore SA1012 a nil context is the case under test
	if _, err := r.Run(nil, mustAgent(t, "b", agent.WithModel("m")), items.UserMessage("hi"), WithSession(s)); !errors.Is(err, ErrInvalidConfig) || s.loads.Load() != 0 { //nolint:staticcheck // nil context under test
		t.Fatalf("nil ctx: %v", err)
	}
}

// --- loaded history validation ---

func TestRunWithSessionRejectsDanglingCall(t *testing.T) {
	s := session.NewMemory()
	v, _ := s.Append(context.Background(), 0, []items.Item{userItem("q"), callItem("c1", "t", `{}`)})
	fake := faketest.New(resp(faketest.TextResponse("x")))
	r := mustRunner(t, WithProvider(fake))
	_, err := runSession(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "hi")
	if !errors.Is(err, session.ErrInvalidHistory) {
		t.Fatalf("err = %v", err)
	}
	if fake.Calls() != 0 || loadAll(t, s).Version != v {
		t.Fatal("provider called or session changed")
	}
}

func TestRunWithSessionRejectsReusedCallID(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(
		calls(call("c1", "t", `{}`)), text("first"),
		calls(call("c1", "t", `{}`)),
	)
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	if _, err := runSession(t, r, s, a, "q1"); err != nil {
		t.Fatal(err)
	}
	before := loadAll(t, s)
	_, err := runSession(t, r, s, a, "q2")
	if !errors.Is(err, ErrDuplicateToolCall) {
		t.Fatalf("err = %v", err)
	}
	if n.Load() != 1 {
		t.Fatalf("handler ran %d times", n.Load())
	}
	if after := loadAll(t, s); after.Version != before.Version || len(after.Items) != len(before.Items) {
		t.Fatal("session changed after failed run")
	}
}

// --- commit semantics ---

func TestRunWithSessionPersistedOrderToolAndHandoff(t *testing.T) {
	var na, nb atomic.Int32
	a, b := pair(t, &na, &nb)
	fake := routedProvider(map[string][]faketest.Response{
		"model-a": {calls(call("t1", "a_tool", `{}`)), calls(hcall("h1", "transfer_to_b"))},
		"model-b": {text("from B")},
	})
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	res, err := runSession(t, r, s, a, "hi")
	if err != nil || res.LastAgent != b {
		t.Fatalf("%+v %v", res, err)
	}
	h := loadAll(t, s)
	if got := kinds(h.Items); got != "u:hi c:t1 r:t1 c:h1 r:h1 a:from B" {
		t.Fatalf("session = %s", got)
	}
	if out := h.Items[4].ToolResult.Output; out != `{"assistant":"B"}` {
		t.Fatalf("transfer record = %s", out)
	}
	if h.Version != 1 {
		t.Fatalf("expected a single atomic append, version = %d", h.Version)
	}
}

func TestRunWithSessionCorrelatedResults(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(calls(call("x", "t", `{}`), call("y", "t", `{}`), call("z", "t", `{}`)), text("done"))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	if _, err := runSession(t, r, s, a, "go"); err != nil {
		t.Fatal(err)
	}
	if got := kinds(loadAll(t, s).Items); got != "u:go c:x c:y c:z r:x r:y r:z a:done" {
		t.Fatalf("session = %s", got)
	}
}

func TestRunWithSessionNoPersistenceOnFailure(t *testing.T) {
	providerErr := errors.New("provider down")
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))

	cases := map[string]struct {
		responses []faketest.Response
		opts      []Option
		cancel    bool
		want      error
	}{
		"provider error after side effect": {responses: []faketest.Response{calls(call("c1", "t", `{}`)), {Err: providerErr}}, want: providerErr},
		"invalid response":                 {responses: []faketest.Response{resp(model.Response{})}, want: model.ErrInvalidResponse},
		"unknown tool":                     {responses: []faketest.Response{calls(call("c1", "nope", `{}`))}, want: ErrToolNotFound},
		"turn budget":                      {responses: []faketest.Response{calls(call("c1", "t", `{}`))}, opts: []Option{WithMaxTurns(1)}, want: ErrMaxTurnsExceeded},
		"tool call budget":                 {responses: []faketest.Response{calls(call("c1", "t", `{}`), call("c2", "t", `{}`))}, opts: []Option{WithMaxToolCalls(1)}, want: ErrToolCallBudgetExceeded},
		"cancellation":                     {responses: []faketest.Response{{WaitForCancel: true}}, cancel: true, want: context.Canceled},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			s := session.NewMemory()
			v, _ := s.Append(context.Background(), 0, []items.Item{userItem("old"), assistantItem("reply")})
			fake := faketest.New(tc.responses...)
			if tc.cancel {
				started := make(chan struct{})
				tc.responses[0].Started = started
				fake = faketest.New(tc.responses...)
				ctx, cancel := context.WithCancel(context.Background())
				go func() { <-started; cancel() }()
				r := mustRunner(t, append([]Option{WithProvider(fake)}, tc.opts...)...)
				_, err := r.Run(ctx, a, items.UserMessage("hi"), WithSession(s))
				checkFailure(t, err, tc.want)
			} else {
				r := mustRunner(t, append([]Option{WithProvider(fake)}, tc.opts...)...)
				_, err := runSession(t, r, s, a, "hi")
				checkFailure(t, err, tc.want)
			}
			if h := loadAll(t, s); h.Version != v || kinds(h.Items) != "u:old a:reply" {
				t.Fatalf("session changed: %s v%d", kinds(h.Items), h.Version)
			}
		})
	}
}

func checkFailure(t *testing.T, err, want error) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("err = %v, want %v", err, want)
	}
	if errors.Is(err, ErrSessionCommit) || errors.Is(err, ErrSessionLoad) || errors.Is(err, session.ErrConflict) {
		t.Fatalf("execution error matches a session error: %v", err)
	}
	var ce *SessionCommitError
	if errors.As(err, &ce) {
		t.Fatal("execution error is a SessionCommitError")
	}
}

func TestRunWithSessionLoadFailure(t *testing.T) {
	storeErr := errors.New("db unavailable")
	s := newHookSession()
	s.loadErr = storeErr
	fake := faketest.New(resp(faketest.TextResponse("x")))
	r := mustRunner(t, WithProvider(fake))
	res, err := runSession(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "hi")
	if res != nil || !errors.Is(err, ErrSessionLoad) || !errors.Is(err, storeErr) {
		t.Fatalf("%+v %v", res, err)
	}
	if errors.Is(err, ErrSessionCommit) || errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, tool.ErrLimitExceeded) {
		t.Fatalf("load error matches unrelated sentinel: %v", err)
	}
	if fake.Calls() != 0 || s.appends.Load() != 0 {
		t.Fatal("provider called or append attempted after load failure")
	}
}

func TestRunWithSessionCommitFailure(t *testing.T) {
	storeErr := errors.New("disk full")
	s := newHookSession()
	s.appendErr = storeErr
	r := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("answer")))))
	res, err := runSession(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "hi")
	if res != nil {
		t.Fatal("result returned with commit failure")
	}
	if !errors.Is(err, ErrSessionCommit) || !errors.Is(err, storeErr) || errors.Is(err, ErrSessionLoad) ||
		errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, tool.ErrLimitExceeded) || errors.Is(err, ErrAgentToolFailed) {
		t.Fatalf("err = %v", err)
	}
	var ce *SessionCommitError
	if !errors.As(err, &ce) || ce.Result == nil || ce.Result.FinalOutput != "answer" || kinds(ce.Items) != "u:hi a:answer" {
		t.Fatalf("commit error = %+v", ce)
	}
	ce.Items[0].Text = "mutated"
	if h := loadAll(t, s); len(h.Items) != 0 {
		t.Fatal("items persisted despite failure")
	}
	if s.appends.Load() != 1 {
		t.Fatalf("append called %d times, want exactly one attempt", s.appends.Load())
	}
}

func TestRunWithSessionCancellationDuringCommit(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := newHookSession()
	s.onAppend = cancel
	r := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("answer")))))
	res, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"), WithSession(s))
	if res != nil || !errors.Is(err, ErrSessionCommit) || !errors.Is(err, context.Canceled) {
		t.Fatalf("%+v %v", res, err)
	}
	var ce *SessionCommitError
	if !errors.As(err, &ce) || ce.Result.FinalOutput != "answer" {
		t.Fatalf("commit error = %+v", ce)
	}
	if h := loadAll(t, s); len(h.Items) != 0 {
		t.Fatal("items persisted after cancellation")
	}
}

// --- concurrency ---

func TestRunWithSessionConcurrentConflict(t *testing.T) {
	var arrived sync.WaitGroup
	arrived.Add(2)
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		arrived.Done()
		arrived.Wait() // both Runs have loaded the same version
		return faketest.TextResponse("re:" + req.Items[len(req.Items)-1].Text), nil
	})
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	s := session.NewMemory()
	v0, _ := s.Append(context.Background(), 0, []items.Item{userItem("base"), assistantItem("ok")})

	type outcome struct {
		in  string
		res *agent.Result
		err error
	}
	out := make(chan outcome, 2)
	for _, in := range []string{"x", "y"} {
		go func() {
			res, err := r.Run(context.Background(), a, items.UserMessage(in), WithSession(s))
			out <- outcome{in, res, err}
		}()
	}
	var winner string
	conflicts := 0
	for range 2 {
		o := <-out
		switch {
		case o.err == nil:
			winner = o.in
		case errors.Is(o.err, session.ErrConflict) && errors.Is(o.err, ErrSessionCommit) && o.res == nil:
			conflicts++
		default:
			t.Fatalf("unexpected outcome %+v", o)
		}
	}
	if winner == "" || conflicts != 1 {
		t.Fatalf("winner %q conflicts %d", winner, conflicts)
	}
	h := loadAll(t, s)
	if want := "u:base a:ok u:" + winner + " a:re:" + winner; kinds(h.Items) != want || h.Version != v0+1 {
		t.Fatalf("session = %s v%d, want %s", kinds(h.Items), h.Version, want)
	}
}

func TestRunWithSessionClearedDuringRun(t *testing.T) {
	s := session.NewMemory()
	if _, err := s.Append(context.Background(), 0, []items.Item{userItem("old"), assistantItem("reply")}); err != nil {
		t.Fatal(err)
	}
	fake := faketest.NewFunc(func(ctx context.Context, _ model.Request) (model.Response, error) {
		if err := s.Clear(ctx); err != nil {
			return model.Response{}, err
		}
		return faketest.TextResponse("late"), nil
	})
	r := mustRunner(t, WithProvider(fake))
	_, err := runSession(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "hi")
	if !errors.Is(err, session.ErrConflict) {
		t.Fatalf("err = %v", err)
	}
	if h := loadAll(t, s); len(h.Items) != 0 {
		t.Fatalf("cleared session written: %s", kinds(h.Items))
	}
}

// --- AgentTool isolation ---

func TestRunWithSessionAgentToolIsolation(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("p1", "ask_c", "delegated")), text("parent done")},
		"c": {calls(call("c1", "c_tool", `{}`)), text("child answer")},
	})
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	if _, err := runSession(t, r, s, f.p, "hi"); err != nil {
		t.Fatal(err)
	}
	h := loadAll(t, s)
	if got := kinds(h.Items); got != "u:hi c:p1 r:p1 a:parent done" {
		t.Fatalf("session = %s", got)
	}
	if !strings.Contains(h.Items[2].ToolResult.Output, "child answer") {
		t.Fatalf("AgentTool result = %s", h.Items[2].ToolResult.Output)
	}
	if f.cTool.Load() != 1 {
		t.Fatal("child tool did not run")
	}
	// A second Run replays only the parent-visible items to the parent.
	fake2 := routedProvider(map[string][]faketest.Response{"p": {text("next")}})
	if _, err := runSession(t, mustRunner(t, WithProvider(fake2)), s, f.p, "again"); err != nil {
		t.Fatal(err)
	}
	if got := kinds(fake2.Requests()[0].Items); strings.Contains(got, "c1") || strings.Contains(got, "delegated") {
		t.Fatalf("child history leaked: %s", got)
	}
}

// --- budgets ---

func TestRunWithSessionFreshBudgets(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	var seq atomic.Int32
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Items[len(req.Items)-1].Kind == items.ItemUser {
			id := "c" + string(rune('a'+seq.Add(1)))
			return faketest.CallsResponse(call(id, "t", `{}`)), nil
		}
		return faketest.TextResponse("done"), nil
	})
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(2), WithMaxToolCalls(1))
	s := session.NewMemory()
	for i := range 5 {
		res, err := runSession(t, r, s, a, "go")
		if err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
		if res.Turns != 2 || res.RootTurns != 2 {
			t.Fatalf("run %d counted %d/%d turns", i, res.Turns, res.RootTurns)
		}
	}
	if got := len(loadAll(t, s).Items); got != 5*4 {
		t.Fatalf("session holds %d items", got)
	}
}

// --- model boundary ---

func TestRunWithSessionProviderMutationIsolation(t *testing.T) {
	s := session.NewMemory()
	if _, err := s.Append(context.Background(), 0, []items.Item{userItem("q"), callItem("c1", "t", `{"a":1}`), resultItem("c1", "1"), assistantItem("x")}); err != nil {
		t.Fatal(err)
	}
	first := true
	var seen [][]items.Item // deep snapshots taken before mutating
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		seen = append(seen, items.Clone(req.Items))
		req.Items[0].Text = "MUT"
		req.Items[1].ToolCall.Arguments[2] = 'Z'
		req.Items[2].ToolResult.Output = "MUT"
		if first {
			first = false
			return faketest.CallsResponse(call("c2", "t", `{}`)), nil
		}
		return faketest.TextResponse("done"), nil
	})
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	r := mustRunner(t, WithProvider(fake))
	if _, err := runSession(t, r, s, a, "next"); err != nil {
		t.Fatal(err)
	}
	second := seen[1]
	if second[0].Text != "q" || string(second[1].ToolCall.Arguments) != `{"a":1}` || second[2].ToolResult.Output != "1" {
		t.Fatalf("mutation reached later request: %+v", second[:3])
	}
	h := loadAll(t, s)
	if h.Items[0].Text != "q" || string(h.Items[1].ToolCall.Arguments) != `{"a":1}` || h.Items[2].ToolResult.Output != "1" {
		t.Fatal("mutation reached stored history")
	}
	if got := kinds(h.Items); got != "u:q c:c1 r:c1 a:x u:next c:c2 r:c2 a:done" {
		t.Fatalf("session = %s", got)
	}
}

func TestRunWithSessionContinueAfterHandoff(t *testing.T) {
	var na, nb atomic.Int32
	a, b := pair(t, &na, &nb)
	fake := routedProvider(map[string][]faketest.Response{
		"model-a": {calls(hcall("h1", "transfer_to_b")), text("A again")},
		"model-b": {text("B here"), text("B again")},
	})
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	res, err := runSession(t, r, s, a, "hi")
	if err != nil || res.LastAgent != b {
		t.Fatalf("%+v %v", res, err)
	}

	if res, err := runSession(t, r, s, a, "to A"); err != nil || res.FinalOutput != "A again" {
		t.Fatalf("continue with A: %+v %v", res, err)
	}
	reqA := requestsFor(fake, "model-a")[1]
	if reqA.Instructions != "be A" || !strings.HasPrefix(kinds(reqA.Items), "u:hi c:h1 r:h1 a:B here") {
		t.Fatalf("request with starting agent = %s / %q", kinds(reqA.Items), reqA.Instructions)
	}

	if res, err := runSession(t, r, s, res.LastAgent, "to B"); err != nil || res.FinalOutput != "B again" {
		t.Fatalf("continue with LastAgent: %+v %v", res, err)
	}
	reqB := requestsFor(fake, "model-b")[1]
	if reqB.Instructions != "be B" || !strings.HasSuffix(kinds(reqB.Items), "u:to A a:A again u:to B") {
		t.Fatalf("request with LastAgent = %s", kinds(reqB.Items))
	}
}

func TestRunWithSessionDoesNotStartGoroutines(t *testing.T) {
	var stacks string
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(fake))
	if _, err := runSession(t, r, session.NewMemory(), mustAgent(t, "a", agent.WithModel("m")), "hi"); err != nil {
		t.Fatal(err)
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
}

func TestRunWithoutSessionUnchanged(t *testing.T) {
	fake := faketest.New(resp(faketest.TextResponse("ok")))
	r := mustRunner(t, WithProvider(fake))
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := kinds(fake.Requests()[0].Items); got != "u:hi" {
		t.Fatalf("request = %s", got)
	}
}
