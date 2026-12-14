package runner

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

// The tests in contracts_b_*_test.go check the documented contracts of the
// Runner, run state, results, hooks, streams, and errors: ownership and
// aliasing, zero values and nil, errors.Is and errors.As, cancellation, and
// concurrent use.

// ctxNil is a nil context.Context, to test the documented nil behavior.
var ctxNil context.Context

func TestContractRunnerZeroAndNilFailBeforeIO(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	sess := session.NewMemory()
	ctx := context.Background()
	for name, r := range map[string]*Runner{"zero": {}, "nil": nil} {
		t.Run(name, func(t *testing.T) {
			check := func(what string, err error) {
				t.Helper()
				if !errors.Is(err, ErrInvalidConfig) {
					t.Errorf("%s: err = %v, want ErrInvalidConfig", what, err)
				}
			}
			_, err := r.Run(ctx, ag, items.UserMessage("hi"))
			check("Run", err)
			_, err = r.Run(ctx, ag, items.UserMessage("hi"), WithSession(sess))
			check("Run+Session", err)
			_, err = r.RunStreamed(ctx, ag, items.UserMessage("hi"))
			check("RunStreamed", err)
			_, err = r.RunStreamed(ctx, ag, items.UserMessage("hi"), WithSession(sess))
			check("RunStreamed+Session", err)
			_, err = r.Resume(ctx, ag, &RunState{})
			check("Resume", err)
			_, err = r.ResumeStreamed(ctx, ag, &RunState{})
			check("ResumeStreamed", err)
			_, err = r.Resume(ctx, ag, &RunState{}, WithSession(sess))
			check("Resume+Session", err)
			_, err = r.ResumeStreamed(ctx, ag, &RunState{}, WithSession(sess))
			check("ResumeStreamed+Session", err)
			// Options on a zero Runner still fail the same way.
			_, err = r.Run(ctx, ag, items.UserMessage("hi"), OverrideMaxTurns(2))
			check("Run with option", err)
		})
	}
}

func TestContractNilArguments(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	var typedNil *session.Memory

	if _, err := r.Run(ctxNil, ag, items.UserMessage("hi")); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil context: %v", err)
	}
	if _, err := r.RunStreamed(ctxNil, ag, items.UserMessage("hi")); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil context, streamed: %v", err)
	}
	if _, err := r.Run(context.Background(), nil, items.UserMessage("hi")); !errors.Is(err, agent.ErrInvalid) {
		t.Errorf("nil agent: %v", err)
	}
	if _, err := r.Run(context.Background(), &agent.Agent{}, items.UserMessage("hi")); !errors.Is(err, agent.ErrInvalid) {
		t.Errorf("zero agent: %v", err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("hi"), WithSession(nil)); !errors.Is(err, ErrInvalidRunOption) {
		t.Errorf("nil session: %v", err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("hi"), WithSession(typedNil)); !errors.Is(err, ErrInvalidRunOption) {
		t.Errorf("typed nil session: %v", err)
	}
	if _, err := r.RunStreamed(context.Background(), ag, items.UserMessage("hi"), WithSession(nil)); !errors.Is(err, ErrInvalidRunOption) {
		t.Errorf("nil session, streamed: %v", err)
	}
	if _, err := r.Resume(context.Background(), ag, nil); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("nil state: %v", err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("hi"), nil); !errors.Is(err, ErrInvalidRunOption) {
		t.Errorf("nil run option: %v", err)
	}
	if fake.Calls() != 0 {
		t.Errorf("the provider was called %d times by invalid calls", fake.Calls())
	}
	if _, err := New(nil); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil runner option: %v", err)
	}
	if _, err := New(); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("no provider: %v", err)
	}
	if _, err := New(WithProvider(nil)); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("nil provider: %v", err)
	}
	if _, err := New(WithProvider(fake), WithMaxTurns(0)); !errors.Is(err, ErrInvalidConfig) {
		t.Errorf("invalid option value: %v", err)
	}
}

func TestContractCancelledContextDoesNotCallProvider(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := r.Run(ctx, ag, items.UserMessage("hi")); !errors.Is(err, context.Canceled) {
		t.Errorf("Run: %v", err)
	}
	if _, err := r.Run(ctx, ag, items.UserMessage("hi"), WithSession(session.NewMemory())); !errors.Is(err, context.Canceled) {
		t.Errorf("Run+Session: %v", err)
	}
	stream, err := r.RunStreamed(ctx, ag, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	collect(stream)
	if _, err := stream.Result(); !errors.Is(err, context.Canceled) {
		t.Errorf("RunStreamed: %v", err)
	}
	if fake.Calls() != 0 {
		t.Errorf("the provider was called %d times with a done context", fake.Calls())
	}
}

// TestContractOptionsCopyAtConstruction: the arguments of an option are
// copied when the option is built, so changes made before New or the
// Run call have no effect.
func TestContractOptionsCopyAtConstruction(t *testing.T) {
	var fired []string
	hook := func(name string) hooks.Hooks {
		return hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { fired = append(fired, name); return nil }}
	}
	temp := 0.5
	settings := model.Settings{Temperature: &temp, Extra: map[string]json.RawMessage{"k": json.RawMessage(`1`)}, ExtraHeaders: map[string]string{"X-A": "a"}}
	runSettings := model.Settings{Temperature: model.Ptr(0.25)}
	runHooks := []hooks.Hooks{hook("run")}
	addHooks := []hooks.Hooks{hook("add")}

	runnerHooks := WithRunHooks(runHooks...)
	defaults := WithDefaultModelSettings(settings)
	overrideSettings := OverrideModelSettings(runSettings)
	addOpt := AddRunHooks(addHooks...)
	// Change everything the options were built from.
	runHooks[0] = hook("mutated")
	addHooks[0] = hook("mutated")
	temp = 0.9
	settings.Extra["k"] = json.RawMessage(`2`)
	settings.Extra["other"] = json.RawMessage(`3`)
	settings.ExtraHeaders["X-A"] = "changed"
	*runSettings.Temperature = 0.75

	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")}, faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake), runnerHooks, defaults)
	ag := mustAgent(t, "a", agent.WithModel("m"))
	if _, err := r.Run(context.Background(), ag, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("hi"), overrideSettings, addOpt); err != nil {
		t.Fatal(err)
	}
	want := []string{"run", "run", "add"}
	if len(fired) != len(want) || fired[0] != want[0] || fired[1] != want[1] || fired[2] != want[2] {
		t.Errorf("hooks fired = %v, want %v", fired, want)
	}
	reqs := fake.Requests()
	s := reqs[0].Settings
	if s.Temperature == nil || *s.Temperature != 0.5 || string(s.Extra["k"]) != `1` || len(s.Extra) != 1 || s.ExtraHeaders["X-A"] != "a" {
		t.Errorf("default settings leaked a later change: %+v", s)
	}
	if t2 := reqs[1].Settings.Temperature; t2 == nil || *t2 != 0.25 {
		t.Errorf("override settings leaked a later change: %v", t2)
	}
}

// TestContractRequestSettingsAreNotTheRunnersOwn: a provider that changes
// the settings it receives, through their pointers, must not change the
// Runner's defaults for later Runs.
func TestContractRequestSettingsAreNotTheRunnersOwn(t *testing.T) {
	var seen []float64
	p := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		seen = append(seen, *req.Settings.Temperature)
		*req.Settings.Temperature = 99
		req.Settings.Extra["k"][0] = 'x'
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(p), WithDefaultModelSettings(model.Settings{
		Temperature: model.Ptr(0.5), Extra: map[string]json.RawMessage{"k": json.RawMessage(`1`)}}))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	for range 3 {
		if _, err := r.Run(context.Background(), ag, items.UserMessage("hi")); err != nil {
			t.Fatal(err)
		}
	}
	if len(seen) != 3 || seen[0] != 0.5 || seen[1] != 0.5 || seen[2] != 0.5 {
		t.Errorf("temperatures seen by the provider = %v", seen)
	}
}

// TestContractMessageIsCopied: Run and RunStreamed copy the
// message, its parts, and its history (nested objects included) before they
// return or proceed.
func TestContractMessageIsCopied(t *testing.T) {
	newMsg := func() items.Message {
		return items.Message{
			Text:  "now",
			Parts: []items.ContentPart{items.ImageData("image/png", []byte("PNG"))},
			History: []items.Item{
				{Kind: items.ItemUser, Text: "before"},
				{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "t", Arguments: []byte(`{"a":1}`)}},
				{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c1", Output: "out"}},
			},
		}
	}
	scribble := func(m items.Message) {
		m.Parts[0].Data[0] = 'X'
		m.History[0].Text = "changed"
		m.History[1].ToolCall.Arguments[5] = '9'
		m.History[1].ToolCall.Name = "changed"
		m.History[2].ToolResult.Output = "changed"
	}
	check := func(t *testing.T, req model.Request) {
		t.Helper()
		if len(req.Items) != 4 || req.Items[0].Text != "before" || string(req.Items[1].ToolCall.Arguments) != `{"a":1}` ||
			req.Items[1].ToolCall.Name != "t" || req.Items[2].ToolResult.Output != "out" ||
			string(req.Items[3].Content.Parts[0].Data) != "PNG" {
			t.Errorf("the request saw a later change to the message: %+v", req.Items)
		}
	}
	ag := mustAgent(t, "a", agent.WithModel("m"))
	t.Run("RunStreamed before iterating", func(t *testing.T) {
		fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
		r := mustRunner(t, WithProvider(fake))
		msg := newMsg()
		stream, err := r.RunStreamed(context.Background(), ag, msg)
		if err != nil {
			t.Fatal(err)
		}
		scribble(msg)
		collect(stream)
		if _, err := stream.Result(); err != nil {
			t.Fatal(err)
		}
		check(t, fake.Requests()[0])
	})
	t.Run("Run during the Run", func(t *testing.T) {
		msg := newMsg()
		var got model.Request
		fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
			got = faketest.CloneRequest(req)
			scribble(msg) // the Run copied the message before the provider ran
			return faketest.TextResponse("ok"), nil
		})
		if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, msg); err != nil {
			t.Fatal(err)
		}
		check(t, got)
	})
	t.Run("Run does not change the message", func(t *testing.T) {
		fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
		msg := newMsg()
		if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, msg); err != nil {
			t.Fatal(err)
		}
		want := newMsg()
		if msg.Text != want.Text || string(msg.Parts[0].Data) != "PNG" || string(msg.History[1].ToolCall.Arguments) != `{"a":1}` ||
			msg.History[2].ToolResult.Output != "out" {
			t.Errorf("the Run changed the caller's message: %+v", msg)
		}
	})
}

// retainingSession keeps the slices it hands out and receives, to check that
// the Runner shares none of them with its own state.
type retainingSession struct {
	*session.Memory
	mu       sync.Mutex
	loaded   [][]items.Item
	appended [][]items.Item
}

func (s *retainingSession) Load(ctx context.Context) (session.History, error) {
	h, err := s.Memory.Load(ctx)
	s.mu.Lock()
	s.loaded = append(s.loaded, h.Items)
	s.mu.Unlock()
	return h, err
}

func (s *retainingSession) Append(ctx context.Context, v session.Version, list []items.Item) (session.Version, error) {
	s.mu.Lock()
	s.appended = append(s.appended, list)
	s.mu.Unlock()
	return s.Memory.Append(ctx, v, list)
}

// TestContractSessionItemsAreNotShared: the items a Run loads from, and
// appends to, a Session share no memory with the Run's result, so a Session
// (or the application) that changes what it received or returned later
// does not affect the result.
func TestContractSessionItemsAreNotShared(t *testing.T) {
	mem := session.NewMemory()
	h, err := mem.Load(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mem.Append(context.Background(), h.Version, []items.Item{
		{Kind: items.ItemUser, Text: "old"},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "old1", Name: "t", Arguments: []byte(`{"a":1}`)}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "old1", Output: "o"}},
	}); err != nil {
		t.Fatal(err)
	}
	sess := &retainingSession{Memory: mem}
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	res, err := r.Run(context.Background(), ag, items.UserMessage("new"), WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	before := kinds(res.History())
	// Scribble over everything the Session saw.
	for _, list := range append(sess.loaded, sess.appended...) {
		for i := range list {
			list[i].Text = "scribble"
			if list[i].ToolCall != nil {
				list[i].ToolCall.Arguments[0] = 'X'
			}
		}
	}
	hist := res.History()
	if kinds(hist) != before || hist[0].Text != "old" || string(hist[1].ToolCall.Arguments) != `{"a":1}` || hist[len(hist)-1].Text != "ok" {
		t.Errorf("the result shares memory with the Session: %+v", hist)
	}
}

// TestContractConcurrentRunsShareRunnerAndAgent is the documented use of a
// Runner: one Runner and Agent, many goroutines, each with its own options,
// results, and callbacks. It is meant to run with -race.
func TestContractConcurrentRunsShareRunnerAndAgent(t *testing.T) {
	var hookCalls atomic.Int64
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		return faketest.TextResponse("echo:" + req.Items[len(req.Items)-1].Text), nil
	})
	r := mustRunner(t, WithProvider(fake),
		WithRunHooks(hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { hookCalls.Add(1); return nil }}),
		WithDefaultModelSettings(model.Settings{Temperature: model.Ptr(0.5)}))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	const workers, rounds = 16, 10
	var wg sync.WaitGroup
	errs := make(chan error, workers*rounds)
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range rounds {
				in := string(rune('a'+w)) + string(rune('0'+i))
				res, err := r.Run(context.Background(), ag, items.UserMessage(in), OverrideMaxTurns(1+w%3), OverrideModelSettings(model.Settings{Temperature: model.Ptr(float64(w) / 100)}))
				if err != nil || res.FinalOutput != "echo:"+in {
					errs <- errors.Join(err, errors.New("wrong result for "+in))
					return
				}
				// Reading one result from this goroutine only; the
				// result is the caller's.
				res.FinalItem.Text = "mine"
				if h := res.History(); len(h) != 2 || h[1].Text != "echo:"+in {
					errs <- errors.New("history of " + in + " was changed")
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if got := hookCalls.Load(); got != workers*rounds {
		t.Errorf("hook calls = %d, want %d", got, workers*rounds)
	}
}
