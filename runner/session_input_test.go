package runner

import (
	"context"
	"errors"
	"reflect"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

// seeded returns a hookSession holding items.
func seeded(t *testing.T, list ...items.Item) *hookSession {
	t.Helper()
	s := newHookSession()
	if _, err := s.Memory.Append(context.Background(), 0, list); err != nil {
		t.Fatal(err)
	}
	return s
}

// talk is a stored history of n user/assistant items: u:1 a:2 u:3 ...
func talk(n int) []items.Item {
	list := make([]items.Item, n)
	for i := range list {
		text := string(rune('1' + i))
		if i%2 == 0 {
			list[i] = userItem(text)
		} else {
			list[i] = assistantItem(text)
		}
	}
	return list
}

// lastItems returns a filter keeping the last n items it received.
func lastItems(n int) SessionInputFilter {
	return func(_ context.Context, in SessionInputData) ([]items.Item, error) {
		return in.History[len(in.History)-n:], nil
	}
}

// --- 1.1 configuration ---

func TestSessionInputOptions(t *testing.T) {
	fake := faketest.New()
	fn := lastItems(0)
	cases := map[string]struct {
		opts  []Option
		ok    bool
		limit int
	}{
		"none":           {nil, true, 0},
		"limit":          {[]Option{WithSessionLimit(3)}, true, 3},
		"limit twice":    {[]Option{WithSessionLimit(3), WithSessionLimit(7)}, true, 7},
		"limit zero":     {[]Option{WithSessionLimit(0)}, false, 0},
		"limit negative": {[]Option{WithSessionLimit(-1)}, false, 0},
		"filter":         {[]Option{WithSessionInputFilter(fn)}, true, 0},
		"filter nil":     {[]Option{WithSessionInputFilter(nil)}, false, 0},
		"filter twice":   {[]Option{WithSessionInputFilter(fn), WithSessionInputFilter(fn)}, false, 0},
		"both":           {[]Option{WithSessionInputFilter(fn), WithSessionLimit(2)}, true, 2},
	}
	for name, tc := range cases {
		r, err := New(append([]Option{WithProvider(fake)}, tc.opts...)...)
		if !tc.ok {
			if r != nil || !errors.Is(err, ErrInvalidConfig) || !strings.HasPrefix(err.Error(), "agents: ") {
				t.Errorf("%s: runner = %v, err = %v", name, r, err)
			}
			continue
		}
		if err != nil || r.sessionLimit != tc.limit {
			t.Errorf("%s: limit = %d, err = %v", name, r.sessionLimit, err)
		}
	}
}

// --- 1.2 error type ---

func TestSessionInputFilterError(t *testing.T) {
	cause := errors.New("boom")
	e := error(&SessionInputFilterError{Err: cause})
	var fe *SessionInputFilterError
	if !errors.Is(e, ErrSessionInputFilter) || !errors.Is(e, cause) || !errors.As(e, &fe) {
		t.Fatalf("matching: %v", e)
	}
	if got := e.Error(); got != "agents: session input filter failed: boom" {
		t.Fatalf("message = %q", got)
	}
	panicked := error(&SessionInputFilterError{})
	if got := panicked.Error(); got != "agents: session input filter failed: function panicked" {
		t.Fatalf("panic message = %q", got)
	}
	for _, err := range []error{e, panicked} {
		for _, other := range []error{session.ErrInvalidHistory, ErrSessionLoad, ErrSessionCommit, session.ErrConflict, ErrInvalidInput} {
			if errors.Is(err, other) {
				t.Errorf("%v matches %v", err, other)
			}
		}
	}
}

// --- 2.1 trimming ---

func TestLimitHistory(t *testing.T) {
	u, a := userItem, assistantItem
	c := func(id string) items.Item { return callItem(id, "t", `{}`) }
	r := func(id string) items.Item { return resultItem(id, "ok") }
	cases := map[string]struct {
		items []items.Item
		n     int
		want  string
	}{
		"empty":            {nil, 3, ""},
		"under the limit":  {[]items.Item{u("1"), a("2")}, 5, "u:1 a:2"},
		"exact":            {[]items.Item{u("1"), a("2")}, 2, "u:1 a:2"},
		"plain cut":        {[]items.Item{u("1"), a("2"), u("3"), a("4")}, 2, "u:3 a:4"},
		"orphan at start":  {[]items.Item{u("1"), c("x"), r("x"), a("2"), u("3")}, 3, "a:2 u:3"},
		"pair inside":      {[]items.Item{u("1"), c("x"), r("x"), a("2")}, 3, "c:x r:x a:2"},
		"orphan in middle": {[]items.Item{u("1"), c("x"), c("y"), r("x"), r("y"), a("2")}, 4, "c:y r:y a:2"},
		"parallel split":   {[]items.Item{c("x"), c("y"), c("z"), r("x"), r("y"), r("z")}, 4, "c:z r:z"},
		"only orphans":     {[]items.Item{c("x"), c("y"), r("x"), r("y")}, 2, ""},
		"limit one":        {[]items.Item{u("1"), c("x"), r("x")}, 1, ""},
	}
	for name, tc := range cases {
		if _, err := validateSessionHistory(tc.items); err != nil {
			t.Fatalf("%s: input is invalid: %v", name, err)
		}
		before := kinds(tc.items)
		got := limitHistory(tc.items, tc.n)
		if kinds(got) != tc.want {
			t.Errorf("%s: got %q, want %q", name, kinds(got), tc.want)
		}
		if len(got) > tc.n {
			t.Errorf("%s: %d items exceed the limit %d", name, len(got), tc.n)
		}
		if _, err := validateSessionHistory(got); err != nil {
			t.Errorf("%s: result is invalid: %v", name, err)
		}
		if kinds(tc.items) != before {
			t.Errorf("%s: input changed", name)
		}
	}
}

// --- 2.2 limit in a Run ---

func TestSessionLimitRun(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	cases := map[string]struct {
		stored []items.Item
		limit  int
		want   string
	}{
		"latest two":  {talk(6), 2, "u:5 a:6 u:q"},
		"not reached": {talk(3), 10, "u:1 a:2 u:3 u:q"},
		"orphaned result": {[]items.Item{userItem("1"), callItem("x", "t", `{}`), resultItem("x", "ok"),
			assistantItem("2"), userItem("3")}, 3, "a:2 u:3 u:q"},
		"pair inside": {[]items.Item{userItem("1"), callItem("x", "t", `{}`), resultItem("x", "ok"),
			assistantItem("2")}, 3, "c:x r:x a:2 u:q"},
	}
	for name, tc := range cases {
		s := seeded(t, tc.stored...)
		before := loadAll(t, s)
		fake := faketest.New(text("answer"))
		res, err := runSession(t, mustRunner(t, WithProvider(fake), WithSessionLimit(tc.limit)), s, a, "q")
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got := kinds(fake.Requests()[0].Items); got != tc.want {
			t.Errorf("%s: request = %q, want %q", name, got, tc.want)
		}
		if got := kinds(res.History()); got != tc.want+" a:answer" {
			t.Errorf("%s: history = %q", name, got)
		}
		if got := kinds(res.NewItems()); got != "a:answer" {
			t.Errorf("%s: new items = %q", name, got)
		}
		after := loadAll(t, s)
		if got, want := kinds(after.Items), kinds(tc.stored)+" u:q a:answer"; got != want {
			t.Errorf("%s: stored = %q, want %q", name, got, want)
		}
		if after.Version != before.Version+1 || s.appends.Load() != 1 {
			t.Errorf("%s: version %d -> %d, appends %d", name, before.Version, after.Version, s.appends.Load())
		}
	}
}

// corruptSession returns items that break the history rules.
type corruptSession struct {
	*session.Memory
	items []items.Item
}

func (c corruptSession) Load(context.Context) (session.History, error) {
	return session.History{Items: c.items, Version: 1}, nil
}

func TestSessionLimitValidatesCompleteHistory(t *testing.T) {
	// The orphaned result is outside the window of two.
	s := corruptSession{session.NewMemory(), []items.Item{resultItem("ghost", "x"), userItem("1"), assistantItem("2")}}
	fake := faketest.New(text("never"))
	filtered := 0
	r := mustRunner(t, WithProvider(fake), WithSessionLimit(2),
		WithSessionInputFilter(func(_ context.Context, in SessionInputData) ([]items.Item, error) {
			filtered++
			return in.History, nil
		}))
	_, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("q"), WithSession(s))
	if !errors.Is(err, session.ErrInvalidHistory) || errors.Is(err, ErrSessionInputFilter) || len(fake.Requests()) != 0 || filtered != 0 {
		t.Fatalf("err = %v, requests = %d, filter runs = %d", err, len(fake.Requests()), filtered)
	}
}

func TestSessionLimitExcludedCallIDStaysUsed(t *testing.T) {
	for name, opt := range map[string]Option{
		"limit":  WithSessionLimit(1),
		"filter": WithSessionInputFilter(lastItems(1)),
	} {
		var n atomic.Int32
		a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
		s := seeded(t, userItem("1"), callItem("c1", "t", `{}`), resultItem("c1", "ok"), assistantItem("2"))
		before := loadAll(t, s)
		fake := faketest.New(calls(call("c1", "t", `{}`)), text("never"))
		_, err := runSession(t, mustRunner(t, WithProvider(fake), opt), s, a, "q")
		if !errors.Is(err, ErrDuplicateToolCall) || n.Load() != 0 {
			t.Fatalf("%s: err = %v, handler runs = %d", name, err, n.Load())
		}
		if got := kinds(fake.Requests()[0].Items); got != "a:2 u:q" {
			t.Errorf("%s: request = %q", name, got)
		}
		if after := loadAll(t, s); after.Version != before.Version || len(after.Items) != len(before.Items) {
			t.Errorf("%s: session changed after failed run", name)
		}
	}
}

// --- 3.1 filter ---

func TestSessionInputFilterRun(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	summary := func(context.Context, SessionInputData) ([]items.Item, error) {
		return []items.Item{userItem("summary")}, nil
	}
	cases := map[string]struct {
		stored []items.Item
		opts   []Option
		want   string
	}{
		"shorten":     {talk(4), []Option{WithSessionInputFilter(lastItems(1))}, "a:4 u:q"},
		"summary":     {talk(4), []Option{WithSessionInputFilter(summary)}, "u:summary u:q"},
		"drop all":    {talk(4), []Option{WithSessionInputFilter(lastItems(0))}, "u:q"},
		"after limit": {talk(5), []Option{WithSessionLimit(3), WithSessionInputFilter(lastItems(2))}, "a:4 u:5 u:q"},
		"empty store": {nil, []Option{WithSessionInputFilter(summary)}, "u:summary u:q"},
	}
	for name, tc := range cases {
		s := seeded(t, tc.stored...)
		before := loadAll(t, s)
		fake := faketest.New(text("answer"))
		res, err := runSession(t, mustRunner(t, append([]Option{WithProvider(fake)}, tc.opts...)...), s, a, "q")
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got := kinds(fake.Requests()[0].Items); got != tc.want {
			t.Errorf("%s: request = %q, want %q", name, got, tc.want)
		}
		if got := kinds(res.History()); got != tc.want+" a:answer" {
			t.Errorf("%s: history = %q", name, got)
		}
		// The filter's result is never stored.
		after := loadAll(t, s)
		want := strings.TrimSpace(kinds(tc.stored) + " u:q a:answer")
		if got := kinds(after.Items); got != want || after.Version != before.Version+1 {
			t.Errorf("%s: stored = %q (version %d -> %d), want %q", name, got, before.Version, after.Version, want)
		}
	}
}

type sessionCtxKey struct{}

func TestSessionInputFilterInput(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	var got []SessionInputData
	filter := func(ctx context.Context, in SessionInputData) ([]items.Item, error) {
		if ctx.Value(sessionCtxKey{}) != "run" {
			t.Error("filter did not get the Run's context")
		}
		got = append(got, SessionInputData{ExecutionInfo: in.ExecutionInfo,
			History: items.Clone(in.History), Input: items.Clone([]items.Item{in.Input})[0]})
		out := items.Clone(in.History)
		// Writes to the received values must not reach the Run or the store.
		for i := range in.History {
			in.History[i].Text = "CHANGED"
		}
		in.Input.Text = "CHANGED"
		in.Input.Content.Parts[0].Data[0] = 'X'
		return out, nil
	}
	ctx := context.WithValue(context.Background(), sessionCtxKey{}, "run")
	for name, tc := range map[string]struct {
		stored  []items.Item
		opts    []Option
		history string
	}{
		"limited": {talk(5), []Option{WithSessionLimit(2)}, "a:4 u:5"},
		"all":     {talk(3), nil, "u:1 a:2 u:3"},
		"empty":   {nil, nil, ""},
	} {
		got = nil
		s := seeded(t, tc.stored...)
		fake := faketest.New(text("answer"))
		r := mustRunner(t, append([]Option{WithProvider(fake), WithSessionInputFilter(filter)}, tc.opts...)...)
		msg := items.UserMessage("q", items.ImageData("image/png", []byte("png")))
		if _, err := r.Run(ctx, a, msg, WithSession(s)); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(got) != 1 {
			t.Fatalf("%s: filter ran %d times", name, len(got))
		}
		in := got[0]
		if in.Agent != a.Info() || in.Depth != 0 || in.ParentCallID != "" {
			t.Errorf("%s: execution info = %+v", name, in.ExecutionInfo)
		}
		if kinds(in.History) != tc.history || in.Input.Kind != items.ItemUser || in.Input.Text != "q" ||
			len(in.Input.Content.Parts) != 1 || string(in.Input.Content.Parts[0].Data) != "png" {
			t.Errorf("%s: history = %q, input = %+v", name, kinds(in.History), in.Input)
		}
		sent := fake.Requests()[0].Items
		last := sent[len(sent)-1]
		if strings.TrimSpace(tc.history+" u:q") != kinds(sent) || string(last.Content.Parts[0].Data) != "png" {
			t.Errorf("%s: request = %q, part = %q", name, kinds(sent), last.Content.Parts[0].Data)
		}
		stored := loadAll(t, s).Items
		if want := strings.TrimSpace(kinds(tc.stored) + " u:q a:answer"); kinds(stored) != want ||
			string(stored[len(stored)-2].Content.Parts[0].Data) != "png" {
			t.Errorf("%s: stored = %q", name, kinds(stored))
		}
	}
}

func TestSessionInputFilterResultIsCopied(t *testing.T) {
	var kept []items.Item
	filter := func(context.Context, SessionInputData) ([]items.Item, error) {
		kept = []items.Item{userItem("summary")}
		return kept, nil
	}
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		kept[0].Text = "CHANGED" // the application keeps writing to what it returned
		return faketest.TextResponse("answer"), nil
	})
	res, err := runSession(t, mustRunner(t, WithProvider(fake), WithSessionInputFilter(filter)),
		session.NewMemory(), mustAgent(t, "a", agent.WithModel("m")), "q")
	if err != nil || kinds(res.History()) != "u:summary u:q a:answer" {
		t.Fatalf("history = %q, err = %v", kinds(res.History()), err)
	}
}

func TestSessionInputFilterInventedCallIDIsUsed(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	filter := func(context.Context, SessionInputData) ([]items.Item, error) {
		return []items.Item{callItem("made-up", "t", `{}`), resultItem("made-up", "ok")}, nil
	}
	fake := faketest.New(calls(call("made-up", "t", `{}`)), text("never"))
	s := seeded(t, talk(2)...)
	_, err := runSession(t, mustRunner(t, WithProvider(fake), WithSessionInputFilter(filter)), s, a, "q")
	if !errors.Is(err, ErrDuplicateToolCall) || n.Load() != 0 {
		t.Fatalf("err = %v, handler runs = %d", err, n.Load())
	}
}

// --- 3.2 failures ---

func TestSessionInputFilterFailures(t *testing.T) {
	errBoom := errors.New("boom")
	a := mustAgent(t, "a", agent.WithModel("m"))
	cases := map[string]struct {
		fn      SessionInputFilter
		cause   error
		message string
	}{
		"error": {func(context.Context, SessionInputData) ([]items.Item, error) {
			return []items.Item{userItem("SECRET-ITEM")}, errBoom
		}, errBoom, "agents: session input filter failed: boom"},
		"panic": {func(context.Context, SessionInputData) ([]items.Item, error) { panic("SECRET-PANIC") },
			nil, "agents: session input filter failed: function panicked"},
		"orphan result": {func(context.Context, SessionInputData) ([]items.Item, error) {
			return []items.Item{userItem("SECRET-ITEM"), {Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "ghost", Output: "SECRET-ITEM"}}}, nil
		}, nil, "filtered history item 1 is a tool result that answers no earlier pending call"},
		"bad shape": {func(context.Context, SessionInputData) ([]items.Item, error) {
			return []items.Item{{Kind: items.ItemToolCall}}, nil
		}, nil, "filtered history item 0"},
		"dangling call": {func(context.Context, SessionInputData) ([]items.Item, error) {
			return []items.Item{callItem("x", "t", `{}`)}, nil
		}, nil, "filtered history 1 tool call(s) have no result"},
	}
	for name, tc := range cases {
		s := seeded(t, talk(2)...)
		before := loadAll(t, s)
		fake := faketest.New(text("never"))
		res, err := runSession(t, mustRunner(t, WithProvider(fake), WithSessionInputFilter(tc.fn)), s, a, "q")
		var fe *SessionInputFilterError
		if res != nil || !errors.Is(err, ErrSessionInputFilter) || !errors.As(err, &fe) || errors.Is(err, session.ErrInvalidHistory) {
			t.Fatalf("%s: res = %v, err = %v", name, res, err)
		}
		if tc.cause != nil && !errors.Is(err, tc.cause) {
			t.Errorf("%s: cause lost: %v", name, err)
		}
		if (name == "panic") != (fe.Err == nil) {
			t.Errorf("%s: Err = %v", name, fe.Err)
		}
		msg := err.Error()
		if !strings.Contains(msg, tc.message) || !strings.HasPrefix(msg, "agents: ") ||
			strings.Contains(msg, "SECRET") {
			t.Errorf("%s: message = %q", name, msg)
		}
		after := loadAll(t, s)
		if len(fake.Requests()) != 0 || after.Version != before.Version || s.appends.Load() != 0 {
			t.Errorf("%s: requests = %d, version %d -> %d", name, len(fake.Requests()), before.Version, after.Version)
		}
	}
}

func TestSessionInputFilterCancelled(t *testing.T) {
	errBoom := errors.New("boom")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	fake := faketest.New(text("never"))
	s := seeded(t, talk(2)...)
	r := mustRunner(t, WithProvider(fake), WithSessionInputFilter(func(context.Context, SessionInputData) ([]items.Item, error) {
		cancel()
		return nil, errBoom
	}))
	res, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("q"), WithSession(s))
	if res != nil || !errors.Is(err, context.Canceled) || errors.Is(err, errBoom) || errors.Is(err, ErrSessionInputFilter) {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if len(fake.Requests()) != 0 || s.appends.Load() != 0 {
		t.Fatal("run continued after cancellation")
	}
}

// --- 3.3 order and scope ---

func TestSessionInputFilterOrder(t *testing.T) {
	var (
		order  []string
		stacks string
	)
	guard, err := guardrail.NewInput("g", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		order = append(order, "guardrail")
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(guard))
	hooks := hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error {
		order = append(order, "agent start")
		return nil
	}}
	filter := func(_ context.Context, in SessionInputData) ([]items.Item, error) {
		order = append(order, "filter")
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return in.History, nil
	}
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		order = append(order, "model")
		return faketest.TextResponse("answer"), nil
	})
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks), WithSessionInputFilter(filter))
	if _, err := runSession(t, r, seeded(t, talk(2)...), a, "q"); err != nil {
		t.Fatal(err)
	}
	if order[0] != "filter" || !reflect.DeepEqual(sortedCopy(order), sortedCopy([]string{"filter", "guardrail", "agent start", "model"})) {
		t.Fatalf("order = %v", order)
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
}

func sortedCopy(in []string) []string {
	out := append([]string(nil), in...)
	for i := range out {
		for j := i + 1; j < len(out); j++ {
			if out[j] < out[i] {
				out[i], out[j] = out[j], out[i]
			}
		}
	}
	return out
}

func TestSessionInputScope(t *testing.T) {
	runs := 0
	filter := func(context.Context, SessionInputData) ([]items.Item, error) {
		runs++
		return nil, errors.New("must not run")
	}
	opts := func(p model.Provider) []Option {
		return []Option{WithProvider(p), WithSessionLimit(1), WithSessionInputFilter(filter)}
	}
	a := mustAgent(t, "a", agent.WithModel("m"))

	// A plain Run.
	fake := faketest.New(text("answer"))
	if _, err := mustRunner(t, opts(fake)...).Run(context.Background(), a, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	// A message history is sent whole.
	fake = faketest.New(text("answer"))
	msg := items.UserMessage("q")
	msg.History = talk(4)
	if _, err := mustRunner(t, opts(fake)...).Run(context.Background(), a, msg); err != nil {
		t.Fatal(err)
	}
	if got := kinds(fake.Requests()[0].Items); got != "u:1 a:2 u:3 a:4 u:q" {
		t.Errorf("message history request = %q", got)
	}
	if runs != 0 {
		t.Fatalf("filter ran %d times without a Session", runs)
	}

	// A nested AgentTool execution starts from its input alone, and the
	// filter runs once, for the root.
	runs = 0
	pass := func(_ context.Context, in SessionInputData) ([]items.Item, error) { runs++; return in.History, nil }
	child := mustAgent(t, "C", agent.WithModel("c"))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
	routed := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "task")), text("done")},
		"c": {text("child answer")},
	})
	r := mustRunner(t, WithProvider(routed), WithSessionLimit(1), WithSessionInputFilter(pass))
	if _, err := runSession(t, r, seeded(t, talk(4)...), parent, "q"); err != nil {
		t.Fatal(err)
	}
	if got := kinds(requestsFor(routed, "c")[0].Items); got != "u:task" || runs != 1 {
		t.Errorf("nested request = %q, filter runs = %d", got, runs)
	}
	if got := kinds(requestsFor(routed, "p")[0].Items); got != "a:4 u:q" {
		t.Errorf("parent request = %q", got)
	}
}

// --- 4.1 streaming ---

func TestStreamSessionLimitAndFilter(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	script := func() []faketest.Stream {
		return []faketest.Stream{faketest.CallsStream(call("c9", "t", `{}`)), faketest.TextStream("final ", "answer")}
	}
	opts := func(p model.Provider) []Option {
		return []Option{WithProvider(p), WithSessionLimit(3), WithSessionInputFilter(lastItems(2))}
	}
	plainFake, plainSession := faketest.NewStreaming(script()...), seeded(t, talk(5)...)
	want, err := runSession(t, mustRunner(t, opts(plainFake)...), plainSession, a, "q")
	if err != nil {
		t.Fatal(err)
	}
	streamFake, streamSession := faketest.NewStreaming(script()...), seeded(t, talk(5)...)
	st := mustSessionStream(t, mustRunner(t, opts(streamFake)...), streamSession, a, "q")
	collect(st)
	got, err := st.Result()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(plainFake.Requests(), streamFake.Requests()) {
		t.Errorf("requests differ:\n plain  %+v\n stream %+v", plainFake.Requests(), streamFake.Requests())
	}
	if first := kinds(streamFake.Requests()[0].Items); first != "a:4 u:5 u:q" {
		t.Errorf("first request = %q", first)
	}
	if kinds(got.History()) != kinds(want.History()) || got.FinalOutput != want.FinalOutput {
		t.Errorf("history %q vs %q", kinds(got.History()), kinds(want.History()))
	}
	p, s := loadAll(t, plainSession), loadAll(t, streamSession)
	if kinds(p.Items) != kinds(s.Items) || p.Version != s.Version ||
		kinds(s.Items) != "u:1 a:2 u:3 a:4 u:5 u:q c:c9 r:c9 a:final answer" {
		t.Errorf("stored: plain %q, stream %q", kinds(p.Items), kinds(s.Items))
	}
}

func TestStreamSessionInputFilterFailure(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("x"))
	s := seeded(t, talk(2)...)
	r := mustRunner(t, WithProvider(f), WithSessionInputFilter(func(context.Context, SessionInputData) ([]items.Item, error) {
		return nil, errors.New("boom")
	}))
	st := mustSessionStream(t, r, s, mustAgent(t, "a", agent.WithModel("m")), "q")
	assertOrder(t, collect(st), "finished:error")
	if _, err := st.Result(); !errors.Is(err, ErrSessionInputFilter) {
		t.Fatalf("err = %v", err)
	}
	if g, sn, _ := f.Counts(); g+sn != 0 || s.appends.Load() != 0 {
		t.Fatal("model invoked or session written after a filter failure")
	}
}
