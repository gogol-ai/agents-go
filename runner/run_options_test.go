package runner

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

func TestRunOptionValidation(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New()))
	chained := mustRunner(t, WithProvider(faketest.NewChaining()), WithResponseChaining())
	cases := map[string]struct {
		r    *Runner
		opts []RunOption
	}{
		"nil":                {r, []RunOption{nil}},
		"empty model":        {r, []RunOption{OverrideModel(" ")}},
		"model twice":        {r, []RunOption{OverrideModel("a"), OverrideModel("b")}},
		"nil provider":       {r, []RunOption{OverrideProvider(nil)}},
		"typed nil provider": {r, []RunOption{OverrideProvider((*typedNilProvider)(nil))}},
		"provider twice":     {r, []RunOption{OverrideProvider(faketest.New()), OverrideProvider(faketest.New())}},
		"bad settings":       {r, []RunOption{OverrideModelSettings(model.Settings{MaxOutputTokens: model.Ptr(0)})}},
		"settings twice":     {r, []RunOption{OverrideModelSettings(model.Settings{}), OverrideModelSettings(model.Settings{})}},
		"zero turns":         {r, []RunOption{OverrideMaxTurns(0)}},
		"nil session":        {r, []RunOption{WithSession(nil)}},
		"typed nil session":  {r, []RunOption{WithSession((*session.Memory)(nil))}},
		"session twice":      {r, []RunOption{WithSession(session.NewMemory()), WithSession(session.NewMemory())}},
		"turns twice":        {r, []RunOption{OverrideMaxTurns(2), OverrideMaxTurns(3)}},
		"hooks twice":        {r, []RunOption{AddRunHooks(), AddRunHooks()}},
		"chaining provider":  {chained, []RunOption{OverrideProvider(faketest.New())}},
	}
	for name, c := range cases {
		if _, _, err := c.r.withRunOptions(c.opts); !errors.Is(err, ErrInvalidRunOption) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if eff, sess, err := r.withRunOptions(nil); err != nil || eff != &r.executor || sess != nil {
		t.Fatalf("no options: %p %v", eff, err)
	}
}

// A Session is a parameter of the call, not configuration: alone it leaves
// the Runner's executor shared, and with an override it is still returned.
func TestWithSessionIsPerCall(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New()))
	sess := session.NewMemory()
	eff, got, err := r.withRunOptions([]RunOption{WithSession(sess)})
	if err != nil || eff != &r.executor || got != sess {
		t.Fatalf("session only: %p %v %v", eff, got, err)
	}
	eff, got, err = r.withRunOptions([]RunOption{WithSession(sess), OverrideModel("m")})
	if err != nil || eff == &r.executor || eff.model != "m" || got != sess {
		t.Fatalf("session with override: %p %v %v", eff, got, err)
	}
	if _, got, _ := r.withRunOptions([]RunOption{OverrideModel("m")}); got != nil {
		t.Fatalf("no session option: %v", got)
	}
}

func TestRunOptionsLeaveRunnerUnchanged(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New()), WithRunHooks(hooks.Hooks{}))
	before := *r
	eff, _, err := r.withRunOptions([]RunOption{OverrideModel("m"), OverrideProvider(faketest.New()),
		OverrideModelSettings(model.Settings{Temperature: model.Ptr(0.0)}), OverrideMaxTurns(4), AddRunHooks(hooks.Hooks{})})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(before, *r) || eff == &r.executor || len(eff.hooks) != 2 || eff.model != "m" {
		t.Fatalf("runner changed or override missing: %+v", eff)
	}
}

func TestRunOptionDerivedLimits(t *testing.T) {
	derived := mustRunner(t, WithProvider(faketest.New()))
	eff, _, _ := derived.withRunOptions([]RunOption{OverrideMaxTurns(30)})
	if c := eff.config; c.MaxTurns != 30 || c.MaxTotalTurns != 30 || c.MaxToolCalls != defaultMaxToolCalls(30) {
		t.Fatalf("derived = %+v", c)
	}
	explicit := mustRunner(t, WithProvider(faketest.New()), WithMaxTotalTurns(50), WithMaxToolCalls(7))
	eff, _, _ = explicit.withRunOptions([]RunOption{OverrideMaxTurns(30)})
	if c := eff.config; c.MaxTurns != 30 || c.MaxTotalTurns != 50 || c.MaxToolCalls != 7 {
		t.Fatalf("explicit = %+v", c)
	}
	totalOnly := mustRunner(t, WithProvider(faketest.New()), WithMaxTotalTurns(50))
	eff, _, _ = totalOnly.withRunOptions([]RunOption{OverrideMaxTurns(30)})
	if c := eff.config; c.MaxTotalTurns != 50 || c.MaxToolCalls != defaultMaxToolCalls(50) {
		t.Fatalf("total only = %+v", c)
	}
}

func TestRunOptionInvalidOnEveryEntryPoint(t *testing.T) {
	fake := faketest.New(text("never"))
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("m"))
	ctx, s, bad := context.Background(), session.NewMemory(), OverrideMaxTurns(0)
	st := &RunState{}
	msg := items.UserMessage("hi")
	// The four entry points, each with and without a Session.
	calls := map[string]func() error{
		"Run":         func() error { _, err := r.Run(ctx, a, msg, bad); return err },
		"Run+Session": func() error { _, err := r.Run(ctx, a, msg, bad, WithSession(s)); return err },
		"RunStreamed": func() error { _, err := r.RunStreamed(ctx, a, msg, bad); return err },
		"RunStreamed+Session": func() error {
			_, err := r.RunStreamed(ctx, a, msg, bad, WithSession(s))
			return err
		},
		"Resume":         func() error { _, err := r.Resume(ctx, a, st, bad); return err },
		"Resume+Session": func() error { _, err := r.Resume(ctx, a, st, bad, WithSession(s)); return err },
		"ResumeStreamed": func() error { _, err := r.ResumeStreamed(ctx, a, st, bad); return err },
		"ResumeStreamed+Session": func() error {
			_, err := r.ResumeStreamed(ctx, a, st, bad, WithSession(s))
			return err
		},
	}
	for name, call := range calls {
		if err := call(); !errors.Is(err, ErrInvalidRunOption) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if fake.Calls() != 0 {
		t.Fatalf("provider called %d time(s)", fake.Calls())
	}
}

func TestOverrideModelAcrossHandoffAndNested(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("m-c"))
	b := mustAgent(t, "B", agent.WithModel("m-b"), agent.WithAgentTools(mustAgentTool(t, child)))
	a := mustAgent(t, "A", agent.WithModel("m-a"), agent.WithHandoffs(agent.HandoffTo(b)))
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_b", Arguments: json.RawMessage(`{}`)})),
		calls(atcall("1", "c", "task")),
		text("child"),
		text("done"),
	)
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"), OverrideModel("m-x")); err != nil {
		t.Fatal(err)
	}
	for i, req := range fake.Requests() {
		if req.Model != "m-x" {
			t.Fatalf("request %d model = %q", i, req.Model)
		}
	}
	if len(fake.Requests()) != 4 {
		t.Fatalf("requests = %d", len(fake.Requests()))
	}
}

func TestOverrideModelRoutes(t *testing.T) {
	small := faketest.New(text("from small"))
	multi := mustMulti(t, model.WithRoute("small", small))
	a := mustAgent(t, "a", agent.WithModel("big/model"))
	r := mustRunner(t, WithProvider(multi))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, model.ErrNoRoute) {
		t.Fatalf("without override: err = %v", err)
	}
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"), OverrideModel("small/mini"))
	if err != nil || res.FinalOutput != "from small" || small.Requests()[0].Model != "mini" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if _, err := mustRunner(t, WithProvider(multi)).Run(context.Background(), mustAgent(t, "b", agent.WithModel("small/x")), items.UserMessage("hi"), OverrideModel("other/x")); !errors.Is(err, model.ErrNoRoute) {
		t.Fatalf("unroutable override: err = %v", err)
	}
}

func TestOverrideProvider(t *testing.T) {
	base, other := faketest.New(text("base")), faketest.New(text("other"))
	r := mustRunner(t, WithProvider(base))
	res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"), OverrideProvider(other))
	if err != nil || res.FinalOutput != "other" || base.Calls() != 0 || other.Calls() != 1 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}

	// Hosted tools are checked against the overriding provider.
	hosted := mustAgent(t, "h", agent.WithModel("m"), agent.WithHostedTools(model.HostedTool{Provider: "p", Type: "search"}))
	hr := mustRunner(t, WithProvider(faketest.NewHosted(text("ok"))))
	if _, err := hr.Run(context.Background(), hosted, items.UserMessage("hi"), OverrideProvider(faketest.New(text("x")))); !errors.Is(err, ErrUnsupportedHostedTool) {
		t.Fatalf("hosted: err = %v", err)
	}

	// Tool result content is checked against the overriding provider.
	shot := shotTool(t, &recorder{}, "shot", okShot)
	withShot := mustAgent(t, "s", agent.WithModel("m"), agent.WithTools(shot))
	cr := mustRunner(t, WithProvider(contentProvider{Provider: faketest.New(text("ok")), supports: true}))
	if _, err := cr.Run(context.Background(), withShot, items.UserMessage("hi"), OverrideProvider(faketest.New(text("x")))); !errors.Is(err, ErrUnsupportedToolContent) {
		t.Fatalf("tool content: err = %v", err)
	}

	// A streaming Run streams from the overriding provider.
	sp := faketest.NewStreaming(faketest.TextStream("a", "b"))
	st, err := r.RunStreamed(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"), OverrideProvider(sp))
	if err != nil {
		t.Fatal(err)
	}
	assertOrder(t, collect(st), "agent:a", "raw:a", "raw:b", "item:message_output_created:ab", "finished:ab")
}

func TestOverrideModelSettingsLayers(t *testing.T) {
	fake := faketest.New(text("ok"))
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(model.Settings{
		Temperature: model.Ptr(0.7), MaxOutputTokens: model.Ptr(500),
		Extra: map[string]json.RawMessage{"a": json.RawMessage(`1`), "b": json.RawMessage(`1`)},
	}))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{
		Temperature: model.Ptr(0.2), Extra: map[string]json.RawMessage{"b": json.RawMessage(`2`), "c": json.RawMessage(`2`)},
	}))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), OverrideModelSettings(model.Settings{
		Temperature: model.Ptr(0.0), Extra: map[string]json.RawMessage{"c": json.RawMessage(`3`)},
	})); err != nil {
		t.Fatal(err)
	}
	s := fake.Requests()[0].Settings
	if *s.Temperature != 0 || *s.MaxOutputTokens != 500 ||
		string(s.Extra["a"]) != "1" || string(s.Extra["b"]) != "2" || string(s.Extra["c"]) != "3" {
		t.Fatalf("settings = %+v", s)
	}
}

func TestOverrideMaxTurns(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")))
	r := mustRunner(t, WithProvider(loopingProvider(10)), WithMaxTurns(2))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), OverrideMaxTurns(1)); !errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("lower: err = %v", err)
	}
	fake := faketest.New(calls(hcall("c1", "noop")), calls(hcall("c2", "noop")), text("done"))
	r = mustRunner(t, WithProvider(fake), WithMaxTurns(2))
	if res, err := r.Run(context.Background(), a, items.UserMessage("hi"), OverrideMaxTurns(3)); err != nil || res.Turns != 3 {
		t.Fatalf("raise: res = %+v, err = %v", res, err)
	}
}

func TestAddRunHooks(t *testing.T) {
	var log []string
	hook := func(name string) hooks.Hooks {
		return hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { log = append(log, name); return nil }}
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHooks(hook("agent")))
	r := mustRunner(t, WithProvider(faketest.New(text("1"), text("2"))), WithRunHooks(hook("runner")))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), AddRunHooks(hook("run"))); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log, ","); got != "runner,run,agent,runner,agent" {
		t.Fatalf("hooks = %s", got)
	}
}

func TestRunOptionsConcurrentRuns(t *testing.T) {
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		return faketest.TextResponse(req.Model), nil
	})
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "a", agent.WithModel("own"))
	var wg sync.WaitGroup
	errs := make(chan string, 40)
	for i := range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var opts []RunOption
			want := "own"
			if i%2 == 0 {
				opts, want = []RunOption{OverrideModel("small")}, "small"
			}
			res, err := r.Run(context.Background(), a, items.UserMessage("hi"), opts...)
			if err != nil || res.FinalOutput != want {
				errs <- want
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Errorf("run expecting %q failed", e)
	}
}

func TestRunOptionsNotCarriedOverOnResume(t *testing.T) {
	risky, err := tool.FunctionOf("risky", "d", json.RawMessage(`{"type":"object"}`), noopHandler, tool.WithNeedsApproval(tool.RequireApproval()))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("own"), agent.WithTools(risky))
	fake := faketest.New(calls(hcall("c1", "risky")), text("done"))
	r := mustRunner(t, WithProvider(fake))
	_, err = r.Run(context.Background(), a, items.UserMessage("hi"), OverrideModel("override"))
	var paused *InterruptedError
	if !errors.As(err, &paused) {
		t.Fatalf("err = %v", err)
	}
	if err := paused.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resume(context.Background(), a, paused.State); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if reqs[0].Model != "override" || reqs[1].Model != "own" {
		t.Fatalf("models = %q, %q", reqs[0].Model, reqs[1].Model)
	}
}

// TestOptionsReusedAcrossRunners builds Runners from one slice of options,
// concurrently, and checks that no two of them, the options, or a call's
// executor share the memory behind hooks and default settings: a shallow
// DeepEqual of one Runner would not see that.
func TestOptionsReusedAcrossRunners(t *testing.T) {
	opts := []Option{
		WithProvider(faketest.New()),
		WithRunHooks(hooks.Hooks{}, hooks.Hooks{}),
		WithDefaultModelSettings(model.Settings{
			Extra:        map[string]json.RawMessage{"k": json.RawMessage(`1`)},
			ExtraHeaders: map[string]string{"h": "v"},
		}),
		WithMaxTurns(3),
	}
	runners := make([]*Runner, 8)
	errs := make([]error, len(runners))
	var wg sync.WaitGroup
	for i := range runners {
		wg.Add(1)
		go func() {
			defer wg.Done()
			runners[i], errs[i] = New(opts...)
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}

	a, b := runners[0], runners[1]
	if &a.hooks[0] == &b.hooks[0] {
		t.Fatal("two Runners share their hooks")
	}
	a.settings.Extra["k"] = json.RawMessage(`2`)
	a.settings.ExtraHeaders["h"] = "changed"
	for _, r := range []*Runner{b, mustRunner(t, opts...)} {
		if string(r.settings.Extra["k"]) != "1" || r.settings.ExtraHeaders["h"] != "v" {
			t.Fatalf("default settings shared: %+v", r.settings)
		}
	}

	eff, _, err := b.withRunOptions([]RunOption{AddRunHooks(hooks.Hooks{})})
	if err != nil {
		t.Fatal(err)
	}
	if len(eff.hooks) != 3 || len(b.hooks) != 2 || &eff.hooks[0] == &b.hooks[0] {
		t.Fatalf("call hooks alias the Runner's: %d %d", len(eff.hooks), len(b.hooks))
	}
}
