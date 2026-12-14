package runner

import (
	"context"
	"errors"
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

// hosted returns a valid hosted tool of the "test" provider.
func hosted(typ, config string) model.HostedTool {
	return model.HostedTool{Provider: "test", Type: typ, Config: []byte(config)}
}

// --- 1.1 value ---

func TestHostedToolProblem(t *testing.T) {
	valid := []model.HostedTool{
		hosted("search", `{"size":"low"}`),
		hosted("search", `{}`),
		hosted("search", ""),
		hosted("search", "  \n"),
		{Provider: "test", Type: "search"},
	}
	for i, h := range valid {
		if p := model.HostedToolProblem(h); p != "" {
			t.Errorf("valid %d: %s", i, p)
		}
	}
	invalid := map[string]model.HostedTool{
		"no provider": {Type: "search"},
		"no type":     {Provider: "test"},
		"array":       hosted("search", `[1]`),
		"string":      hosted("search", `"x"`),
		"number":      hosted("search", `1`),
		"null":        hosted("search", `null`),
		"broken":      hosted("search", `{"a":`),
	}
	for name, h := range invalid {
		if model.HostedToolProblem(h) == "" {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestCloneHostedTool(t *testing.T) {
	src := hosted("search", `{"a":1}`)
	c := model.CloneHostedTool(src)
	src.Config[2] = 'b'
	if string(c.Config) != `{"a":1}` {
		t.Fatalf("clone shares bytes: %s", c.Config)
	}
	if c := model.CloneHostedTool(hosted("search", " ")); c.Config != nil {
		t.Fatalf("blank config kept: %q", c.Config)
	}
	if model.CloneHostedTools(nil) != nil || model.CloneHostedTools([]model.HostedTool{}) != nil {
		t.Fatal("empty list must clone to nil")
	}
}

// --- 1.2 registration ---

func TestWithHostedToolsRegistration(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"),
		agent.WithHostedTools(hosted("search", `{"n":1}`)),
		agent.WithHostedTools(hosted("files", ""), hosted("search", `{"n":2}`)))
	got := a.HostedTools()
	if len(got) != 3 || got[0].Type != "search" || got[1].Type != "files" || got[2].Type != "search" ||
		string(got[0].Config) != `{"n":1}` || got[1].Config != nil || string(got[2].Config) != `{"n":2}` {
		t.Fatalf("hosted tools = %+v", got)
	}
	if mustAgent(t, "B", agent.WithModel("m")).HostedTools() != nil {
		t.Fatal("agent without hosted tools must return nil")
	}
}

func TestWithHostedToolsIsolation(t *testing.T) {
	cfg := []byte(`{"n":1}`)
	in := []model.HostedTool{{Provider: "test", Type: "search", Config: cfg}}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHostedTools(in...))
	cfg[5] = '9'
	in[0].Type = "changed"
	got := a.HostedTools()
	got[0].Config[5] = '8'
	got[0].Provider = "changed"
	again := a.HostedTools()
	if again[0].Type != "search" || again[0].Provider != "test" || string(again[0].Config) != `{"n":1}` {
		t.Fatalf("agent changed: %+v", again[0])
	}
}

func TestWithHostedToolsInvalid(t *testing.T) {
	const marker = "SECRET-MARKER"
	cases := map[string]model.HostedTool{
		"provider": {Type: "search", Config: []byte(`{"k":"` + marker + `"}`)},
		"type":     {Provider: "test", Config: []byte(`{"k":"` + marker + `"}`)},
		"config":   hosted("search", `["`+marker+`"]`),
	}
	for name, h := range cases {
		_, err := agent.New("A", agent.WithModel("m"), agent.WithHostedTools(hosted("ok", ""), h))
		if !errors.Is(err, agent.ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
			continue
		}
		if strings.Contains(err.Error(), marker) || !strings.Contains(err.Error(), "hosted tool 1") {
			t.Errorf("%s: message %q", name, err)
		}
	}
}

// --- 2.1 requests ---

func TestHostedToolsInRequests(t *testing.T) {
	var n atomic.Int32
	plain := mustAgent(t, "Plain", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)),
		agent.WithHostedTools(hosted("search", `{"n":1}`), hosted("files", "")), agent.WithHandoffs(agent.HandoffTo(plain)))

	mutated := false
	fake := faketest.NewHosted()
	fake.Provider = faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		switch fake.Calls() {
		case 1:
			// A provider that changes its request must not affect later ones.
			req.HostedTools[0].Config[5] = '9'
			req.HostedTools[0].Type = "changed"
			mutated = true
			return faketest.CallsResponse(hcall("c1", "t")), nil
		case 2:
			return faketest.CallsResponse(hcall("h1", "transfer_to_plain")), nil
		}
		return faketest.TextResponse("done"), nil
	})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if len(reqs) != 3 || !mutated {
		t.Fatalf("requests = %d", len(reqs))
	}
	for i := range 2 {
		h := reqs[i].HostedTools
		if len(h) != 2 || h[0].Provider != "test" || h[0].Type != "search" || string(h[0].Config) != `{"n":1}` ||
			h[1].Type != "files" || h[1].Config != nil {
			t.Fatalf("request %d hosted tools = %+v", i, h)
		}
		if got := strings.Join(toolNames(reqs[i].Tools), ","); got != "t,transfer_to_plain" {
			t.Fatalf("request %d tools = %s", i, got)
		}
	}
	if reqs[2].HostedTools != nil {
		t.Fatalf("handoff destination got hosted tools: %+v", reqs[2].HostedTools)
	}

	// The callable definitions are the same as without hosted tools.
	bare := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)), agent.WithHandoffs(agent.HandoffTo(plain)))
	f2 := faketest.New(faketest.Response{Response: faketest.TextResponse("x")})
	if _, err := mustRunner(t, WithProvider(f2)).Run(context.Background(), bare, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(toolNames(f2.Requests()[0].Tools), ","); got != "t,transfer_to_plain" {
		t.Fatalf("tools without hosted = %s", got)
	}
}

func TestHostedToolsInModelHook(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHostedTools(hosted("search", `{"n":1}`)))
	fake := faketest.NewHosted(faketest.Response{Response: faketest.TextResponse("ok")})
	var seen []model.HostedTool
	hooks := hooks.Hooks{OnLLMStart: func(_ context.Context, info hooks.LLMStartInfo) error {
		seen = model.CloneHostedTools(info.Request.HostedTools)
		info.Request.HostedTools[0].Config[5] = '9'
		info.Request.HostedTools[0].Type = "changed"
		return nil
	}}
	if _, err := mustRunner(t, WithProvider(fake), WithRunHooks(hooks)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 1 || seen[0].Type != "search" || string(seen[0].Config) != `{"n":1}` {
		t.Fatalf("hook saw %+v", seen)
	}
	if h := fake.Requests()[0].HostedTools; h[0].Type != "search" || string(h[0].Config) != `{"n":1}` {
		t.Fatalf("hook changed the provider's request: %+v", h)
	}
}

// --- 2.3 support check ---

func TestUnsupportedHostedToolFailsBeforeModelCall(t *testing.T) {
	const marker = "SECRET-MARKER"
	fnTool := hosted("search", `{"k":"`+marker+`"}`)
	withTool := func(name string) *agent.Agent {
		return mustAgent(t, name, agent.WithModel("m"), agent.WithHostedTools(hosted("files", ""), fnTool))
	}
	graphs := map[string]func() *agent.Agent{
		"start": func() *agent.Agent { return withTool("Target") },
		"handoff": func() *agent.Agent {
			return mustAgent(t, "Root", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(withTool("Target"))))
		},
		"agent tool": func() *agent.Agent {
			return mustAgent(t, "Root", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, withTool("Target"))))
		},
	}
	refuseSearch := func(h model.HostedTool) bool { return h.Type != "search" }

	for name, build := range graphs {
		for _, kind := range []string{"no interface", "refuses"} {
			t.Run(name+"/"+kind, func(t *testing.T) {
				var provider model.Provider
				var calls func() int
				if kind == "no interface" {
					f := faketest.New(faketest.Response{Response: faketest.TextResponse("x")})
					provider, calls = f, f.Calls
				} else {
					f := faketest.NewHosted(faketest.Response{Response: faketest.TextResponse("x")})
					f.Supports = refuseSearch
					provider, calls = f, f.Calls
				}
				events := 0
				hooks := hooks.Hooks{
					OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { events++; return nil },
					OnLLMStart:   func(context.Context, hooks.LLMStartInfo) error { events++; return nil },
				}
				r := mustRunner(t, WithProvider(provider), WithRunHooks(hooks))
				ag := build()
				check := func(entry string, err error) {
					t.Helper()
					if !errors.Is(err, ErrUnsupportedHostedTool) {
						t.Fatalf("%s: err = %v", entry, err)
					}
					msg := err.Error()
					if strings.Contains(msg, marker) || !strings.Contains(msg, `"Target"`) ||
						!strings.Contains(msg, `"test"`) {
						t.Fatalf("%s: message %q", entry, msg)
					}
					wantType := `"search"`
					if kind == "no interface" {
						wantType = `"files"` // the first hosted tool is already unsupported
					}
					if !strings.Contains(msg, wantType) {
						t.Fatalf("%s: message %q lacks %s", entry, msg, wantType)
					}
				}
				_, err := r.Run(context.Background(), ag, items.UserMessage("hi"))
				check("Run", err)
				s := newHookSession()
				_, err = r.Run(context.Background(), ag, items.UserMessage("hi"), WithSession(s))
				check("Run+Session", err)
				if s.loads.Load() != 0 || s.appends.Load() != 0 {
					t.Fatalf("session touched: loads %d appends %d", s.loads.Load(), s.appends.Load())
				}
				_, err = r.RunStreamed(context.Background(), ag, items.UserMessage("hi"))
				check("RunStreamed", err)
				_, err = r.RunStreamed(context.Background(), ag, items.UserMessage("hi"), WithSession(s))
				check("RunStreamed+Session", err)
				if calls() != 0 || events != 0 || s.loads.Load() != 0 {
					t.Fatalf("provider calls %d, hook events %d, loads %d", calls(), events, s.loads.Load())
				}
			})
		}
	}
}

func TestUnsupportedHostedToolSkipsGuardrails(t *testing.T) {
	ran := false
	g, err := guardrail.NewInput("g", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		ran = true
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g), agent.WithHostedTools(hosted("search", "")))
	fake := faketest.New()
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, ErrUnsupportedHostedTool) {
		t.Fatalf("err = %v", err)
	}
	if ran || fake.Calls() != 0 {
		t.Fatalf("guardrail ran %v, calls %d", ran, fake.Calls())
	}
}

func TestSupportedHostedToolsRun(t *testing.T) {
	inner := mustAgent(t, "Inner", agent.WithModel("m"), agent.WithHostedTools(hosted("files", "")))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHostedTools(hosted("search", `{"n":1}`)), agent.WithHandoffs(agent.HandoffTo(inner)))
	fake := faketest.NewHosted(faketest.Response{Response: faketest.TextResponse("ok")})
	var asked []string
	fake.Supports = func(h model.HostedTool) bool {
		asked = append(asked, h.Type)
		h.Type = "changed" // the provider gets a copy
		return true
	}
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "ok" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if strings.Join(asked, ",") != "search,files" || fake.Checks() != 2 {
		t.Fatalf("asked %v, checks %d", asked, fake.Checks())
	}
	if a.HostedTools()[0].Type != "search" {
		t.Fatal("support check changed the agent")
	}
	// An Agent without hosted tools needs no provider support.
	plain := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(plain)).Run(context.Background(), mustAgent(t, "P", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
}

// --- 2.4 tool choice ---

func TestToolChoiceWithHostedTools(t *testing.T) {
	var n atomic.Int32
	run := func(t *testing.T, a *agent.Agent, responses ...faketest.Response) []model.Request {
		t.Helper()
		fake := faketest.NewHosted(responses...)
		if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
			t.Fatal(err)
		}
		return fake.Requests()
	}
	text := faketest.Response{Response: faketest.TextResponse("ok")}
	settings := func(c model.ToolChoice) agent.Option { return agent.WithModelSettings(model.Settings{ToolChoice: c}) }

	for _, c := range []model.ToolChoice{model.ToolChoiceAuto, model.ToolChoiceRequired, model.ToolChoiceNone} {
		a := mustAgent(t, "A", agent.WithModel("m"), settings(c), agent.WithHostedTools(hosted("search", "")))
		if got := run(t, a, text)[0].Settings.ToolChoice; got != c {
			t.Errorf("hosted only: choice %v, want %v", got, c)
		}
	}
	bare := mustAgent(t, "A", agent.WithModel("m"), settings(model.ToolChoiceRequired))
	if got := run(t, bare, text)[0].Settings.ToolChoice; got != (model.ToolChoice{}) {
		t.Errorf("no tools: choice %v", got)
	}
	// The reset after a function tool batch is unchanged by hosted tools.
	both := mustAgent(t, "A", agent.WithModel("m"), settings(model.ToolChoiceRequired),
		agent.WithTools(countingTool(t, "t", &n)), agent.WithHostedTools(hosted("search", "")))
	reqs := run(t, both, faketest.Response{Response: faketest.CallsResponse(hcall("c1", "t"))}, text)
	if reqs[0].Settings.ToolChoice != model.ToolChoiceRequired || reqs[1].Settings.ToolChoice != (model.ToolChoice{}) {
		t.Errorf("reset: %v then %v", reqs[0].Settings.ToolChoice, reqs[1].Settings.ToolChoice)
	}
}

// --- 3.1 hosted calls in a Run ---

func TestHostedCallIsRecordedNotExecuted(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHostedTools(hosted("search", "")))
	resp := faketest.ResponseOf(faketest.ProviderOutput("ws_1", "search_call", `{"status":"completed"}`), faketest.TextOutput("m_1", "answer"))
	fake := faketest.NewHosted(faketest.Response{Response: resp}, faketest.Response{Response: faketest.TextResponse("again")})
	toolEvents := 0
	hooks := hooks.Hooks{
		OnToolStart: func(context.Context, hooks.ToolStartInfo) error { toolEvents++; return nil },
		OnToolEnd:   func(context.Context, hooks.ToolEndInfo) error { toolEvents++; return nil },
	}
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks))

	state := r.newRootState(a, "hi")
	res, err := r.runLoop(context.Background(), state, r.runSingleTurn, r.runTools)
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "answer" || res.Turns != 1 || toolEvents != 0 || state.budget.toolCalls != 0 {
		t.Fatalf("res = %+v, tool events %d, tool calls %d", res, toolEvents, state.budget.toolCalls)
	}
	if got := kinds(state.items); got != "u:hi p:search_call a:answer" {
		t.Fatalf("history = %s", got)
	}

	// A Session stores the item and the next Run replays it.
	s := session.NewMemory()
	fake2 := faketest.NewHosted(faketest.Response{Response: resp}, faketest.Response{Response: faketest.TextResponse("again")})
	r2 := mustRunner(t, WithProvider(fake2))
	for _, in := range []string{"hi", "more"} {
		if _, err := runSession(t, r2, s, a, in); err != nil {
			t.Fatal(err)
		}
	}
	if got := kinds(loadAll(t, s).Items); got != "u:hi p:search_call a:answer u:more a:again" {
		t.Fatalf("session = %s", got)
	}
	second := fake2.Requests()[1].Items
	if kinds(second) != "u:hi p:search_call a:answer u:more" || string(second[1].Provider.Data) != `{"status":"completed"}` {
		t.Fatalf("replayed = %s", kinds(second))
	}
}

func TestHostedApprovalRequestStaysRejected(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHostedTools(hosted("remote", "")))
	resp := faketest.ResponseOf(
		faketest.ProviderOutput("l_1", "list_tools", `{"tools":[]}`),
		model.Output{Kind: "approval_request", Payload: []byte(`{"name":"delete_all"}`)},
	)
	fake := faketest.NewHosted(faketest.Response{Response: resp})
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, model.ErrUnsupportedAction) {
		t.Fatalf("err = %v", err)
	}
}
