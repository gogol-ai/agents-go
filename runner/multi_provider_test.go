package runner

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

func mustMulti(t *testing.T, opts ...model.MultiProviderOption) *model.MultiProvider {
	t.Helper()
	m, err := model.NewMultiProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// failRouter fails with an error of its own.
type failRouter struct{ *faketest.Provider }

var errRouterDown = errors.New("router down")

func (failRouter) RouteModel(string) (model.Provider, string, error) { return nil, "", errRouterDown }

// --- 2.2 unroutable Agents ---

func TestUnroutableAgentFailsBeforeModelCall(t *testing.T) {
	graphs := map[string]func() *agent.Agent{
		"start": func() *agent.Agent { return mustAgent(t, "Target", agent.WithModel("lost/model")) },
		"handoff": func() *agent.Agent {
			return mustAgent(t, "Root", agent.WithModel("fast/a"), agent.WithHandoffs(agent.HandoffTo(mustAgent(t, "Target", agent.WithModel("lost/model")))))
		},
		"agent tool": func() *agent.Agent {
			return mustAgent(t, "Root", agent.WithModel("fast/a"),
				agent.WithAgentTools(mustAgentTool(t, mustAgent(t, "Target", agent.WithModel("lost/model")))))
		},
	}
	for name, build := range graphs {
		t.Run(name, func(t *testing.T) {
			fast := faketest.New(text("x"))
			events := 0
			hooks := hooks.Hooks{
				OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { events++; return nil },
				OnLLMStart:   func(context.Context, hooks.LLMStartInfo) error { events++; return nil },
			}
			r := mustRunner(t, WithProvider(mustMulti(t, model.WithRoute("fast", fast))), WithRunHooks(hooks))
			ag := build()
			check := func(entry string, err error) {
				t.Helper()
				if !errors.Is(err, model.ErrNoRoute) {
					t.Fatalf("%s: err = %v", entry, err)
				}
				if !strings.Contains(err.Error(), `"Target"`) || !strings.Contains(err.Error(), `"lost/model"`) {
					t.Fatalf("%s: error does not name the agent and model: %v", entry, err)
				}
			}
			_, err := r.Run(context.Background(), ag, items.UserMessage("hi"))
			check("Run", err)
			sess := &countingSession{Memory: session.NewMemory()}
			_, err = r.Run(context.Background(), ag, items.UserMessage("hi"), WithSession(sess))
			check("Run+Session", err)
			_, err = r.RunStreamed(context.Background(), ag, items.UserMessage("hi"))
			check("RunStreamed", err)
			if fast.Calls() != 0 || events != 0 || sess.loads != 0 {
				t.Fatalf("calls %d, hook events %d, session loads %d", fast.Calls(), events, sess.loads)
			}
		})
	}
}

// countingSession counts Load calls.
type countingSession struct {
	*session.Memory
	loads int
}

func (c *countingSession) Load(ctx context.Context) (session.History, error) {
	c.loads++
	return c.Memory.Load(ctx)
}

func TestRouterErrorOfItsOwnStillHasNoRoute(t *testing.T) {
	r := mustRunner(t, WithProvider(failRouter{faketest.New()}))
	_, err := r.Run(context.Background(), mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, model.ErrNoRoute) || !errors.Is(err, errRouterDown) {
		t.Fatalf("err = %v", err)
	}
}

// --- 2.3 hosted tools per route ---

// opaqueWrapper wraps a provider without saying how it routes.
type opaqueWrapper struct{ inner model.Provider }

func (w opaqueWrapper) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	return w.inner.Generate(ctx, req)
}

func TestHostedToolsAreCheckedAgainstTheRoute(t *testing.T) {
	fnTool := hosted("search", `{"n":1}`)
	searcher := func(modelName string) *agent.Agent {
		return mustAgent(t, "Searcher", agent.WithModel(modelName), agent.WithHostedTools(fnTool))
	}

	t.Run("supported by its route", func(t *testing.T) {
		hostedP := faketest.NewHosted(text("found"))
		plain := faketest.New(text("plain"))
		m := mustMulti(t, model.WithRoute("search", hostedP), model.WithRoute("plain", plain))
		res, err := mustRunner(t, WithProvider(m)).Run(context.Background(), searcher("search/a"), items.UserMessage("hi"))
		if err != nil || res.FinalOutput != "found" {
			t.Fatalf("res = %+v, err = %v", res, err)
		}
		if got := hostedP.Requests()[0]; got.Model != "a" || len(got.HostedTools) != 1 || got.HostedTools[0].Type != "search" {
			t.Fatalf("request = %+v", got)
		}
		if plain.Calls() != 0 || hostedP.Checks() != 1 {
			t.Fatalf("plain calls %d, support checks %d", plain.Calls(), hostedP.Checks())
		}
	})

	t.Run("routed to a provider without support", func(t *testing.T) {
		hostedP := faketest.NewHosted(text("found"))
		plain := faketest.New(text("plain"))
		m := mustMulti(t, model.WithRoute("search", hostedP), model.WithRoute("plain", plain))
		_, err := mustRunner(t, WithProvider(m)).Run(context.Background(), searcher("plain/a"), items.UserMessage("hi"))
		if !errors.Is(err, ErrUnsupportedHostedTool) || hostedP.Calls() != 0 || plain.Calls() != 0 {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("behind a handoff on another route", func(t *testing.T) {
		hostedP := faketest.NewHosted(text("found"))
		hc := hcall("h1", "transfer_to_searcher")
		plain := faketest.New(resp(faketest.CallsResponse(hc)))
		m := mustMulti(t, model.WithRoute("search", hostedP), model.WithRoute("plain", plain))
		root := mustAgent(t, "Root", agent.WithModel("plain/a"), agent.WithHandoffs(agent.HandoffTo(searcher("search/b"))))
		res, err := mustRunner(t, WithProvider(m)).Run(context.Background(), root, items.UserMessage("hi"))
		if err != nil || res.FinalOutput != "found" {
			t.Fatalf("res = %+v, err = %v", res, err)
		}
		if len(plain.Requests()[0].HostedTools) != 0 || len(hostedP.Requests()[0].HostedTools) != 1 {
			t.Fatal("hosted tool reached the wrong provider")
		}
	})

	t.Run("nested routers", func(t *testing.T) {
		hostedP := faketest.NewHosted(text("found"))
		inner := mustMulti(t, model.WithRoute("eu", hostedP))
		outer := mustMulti(t, model.WithRoute("vendor", inner))
		res, err := mustRunner(t, WithProvider(outer)).Run(context.Background(), searcher("vendor/eu/a"), items.UserMessage("hi"))
		if err != nil || res.FinalOutput != "found" || hostedP.Requests()[0].Model != "a" {
			t.Fatalf("res = %+v, err = %v", res, err)
		}
	})

	t.Run("wrapper without ModelRouter fails closed", func(t *testing.T) {
		hostedP := faketest.NewHosted(text("found"))
		wrapped := opaqueWrapper{mustMulti(t, model.WithRoute("search", hostedP))}
		_, err := mustRunner(t, WithProvider(wrapped)).Run(context.Background(), searcher("search/a"), items.UserMessage("hi"))
		if !errors.Is(err, ErrUnsupportedHostedTool) || hostedP.Calls() != 0 {
			t.Fatalf("err = %v", err)
		}
		// Without hosted tools the wrapper still serves the Agent.
		res, err := mustRunner(t, WithProvider(wrapped)).Run(context.Background(), mustAgent(t, "Plain", agent.WithModel("search/a")), items.UserMessage("hi"))
		if err != nil || res.FinalOutput != "found" {
			t.Fatalf("res = %+v, err = %v", res, err)
		}
	})
}

// --- 3.1 Runs across providers ---

func TestHandoffAcrossProviders(t *testing.T) {
	hc := hcall("h1", "transfer_to_specialist")
	first := faketest.CallsResponse(hc)
	first.Usage = usage(3, 1)
	answer := faketest.TextResponse("specialist answer")
	answer.Usage = usage(5, 2)
	fast := faketest.New(resp(first))
	smart := faketest.New(resp(answer))
	m := mustMulti(t, model.WithRoute("fast", fast), model.WithRoute("smart", smart))

	specialist := mustAgent(t, "Specialist", agent.WithModel("smart/model-x"))
	triage := mustAgent(t, "Triage", agent.WithModel("fast/model-a"), agent.WithHandoffs(agent.HandoffTo(specialist)))
	var hookModels []string
	hooks := hooks.Hooks{OnLLMStart: func(_ context.Context, info hooks.LLMStartInfo) error {
		hookModels = append(hookModels, info.Request.Model)
		return nil
	}}
	res, err := mustRunner(t, WithProvider(m), WithRunHooks(hooks)).Run(context.Background(), triage, items.UserMessage("help"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "specialist answer" || res.LastAgent != specialist || res.Turns != 2 ||
		res.Usage.InputTokens != 8 || res.Usage.OutputTokens != 3 {
		t.Fatalf("res = %+v", res)
	}
	if got := fast.Requests()[0]; got.Model != "model-a" || kinds(got.Items) != "u:help" {
		t.Fatalf("first provider got %q %s", got.Model, kinds(got.Items))
	}
	second := smart.Requests()[0]
	if second.Model != "model-x" || len(second.Items) != 3 || second.Items[0].Text != "help" ||
		second.Items[1].Kind != items.ItemToolCall || second.Items[2].Kind != items.ItemToolResult {
		t.Fatalf("second provider got %q %s", second.Model, kinds(second.Items))
	}
	if strings.Join(hookModels, " ") != "fast/model-a smart/model-x" {
		t.Fatalf("hooks saw models %v", hookModels)
	}
}

func TestAgentToolOnAnotherProvider(t *testing.T) {
	fast := faketest.New(calls(atcall("1", "helper", "task")), text("done"))
	smart := faketest.New(text("helper answer"))
	m := mustMulti(t, model.WithRoute("fast", fast), model.WithDefaultRoute(smart))
	helper := mustAgent(t, "Helper", agent.WithModel("org/model-z"))
	parent := mustAgent(t, "Parent", agent.WithModel("fast/a"), agent.WithAgentTools(mustAgentTool(t, helper)))
	res, err := mustRunner(t, WithProvider(m)).Run(context.Background(), parent, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "done" || res.Turns != 3 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if got := smart.Requests()[0]; got.Model != "org/model-z" || kinds(got.Items) != "u:task" {
		t.Fatalf("nested request = %q %s", got.Model, kinds(got.Items))
	}
	var result string
	for _, it := range fast.Requests()[1].Items {
		if it.Kind == items.ItemToolResult {
			result = it.ToolResult.Output
		}
	}
	if !strings.Contains(result, "helper answer") {
		t.Fatalf("tool result = %q", result)
	}
}

// --- 3.2 streamed Run across routes ---

func TestStreamedRunAcrossRoutes(t *testing.T) {
	hc := hcall("h1", "transfer_to_plain")
	streaming := faketest.NewStreaming(faketest.Stream{
		Deltas:   []model.StreamEvent{{Kind: model.StreamFunctionCallArgumentsDelta, Delta: "{}"}},
		Response: faketest.CallsResponse(hc),
	})
	plain := faketest.New(text("plain answer"))
	m := mustMulti(t, model.WithRoute("s", streaming), model.WithRoute("p", plain))
	dest := mustAgent(t, "Plain", agent.WithModel("p/b"))
	root := mustAgent(t, "Root", agent.WithModel("s/a"), agent.WithHandoffs(agent.HandoffTo(dest)))

	s := mustStream(t, mustRunner(t, WithProvider(m)), root, "hi")
	var deltas []string
	for ev := range s.Events() {
		if raw, ok := ev.(RawModelEvent); ok && raw.Event.Kind != model.StreamCompleted {
			deltas = append(deltas, string(raw.AgentID)+":"+raw.Event.Delta)
		}
	}
	res, err := s.Result()
	if err != nil || res.FinalOutput != "plain answer" || res.LastAgent != dest {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if len(deltas) != 1 || deltas[0] != string(root.ID())+":{}" {
		t.Fatalf("deltas = %v", deltas)
	}
	if generates, streams, cleanups := streaming.Counts(); generates != 0 || streams != 1 || cleanups != 1 || plain.Calls() != 1 {
		t.Fatalf("counts: %d %d %d, plain %d", generates, streams, cleanups, plain.Calls())
	}
	assertNoLeftoverGoroutines(t)
}

// --- 3.3 no response chaining ---

func TestMultiProviderRejectsChaining(t *testing.T) {
	inner := faketest.NewChaining(text("x"))
	m := mustMulti(t, model.WithDefaultRoute(inner))
	if supportsChaining(m) {
		t.Fatal("a multi provider must not report chaining support")
	}
	if _, err := New(WithProvider(m), WithResponseChaining()); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("New: %v", err)
	}
	msg := items.UserMessage("more")
	msg.PreviousResponseID = "resp_1"
	_, err := mustRunner(t, WithProvider(m)).Run(context.Background(), mustAgent(t, "A", agent.WithModel("m")), msg)
	if !errors.Is(err, ErrInvalidInput) || inner.Calls() != 0 {
		t.Fatalf("Run: %v, calls %d", err, inner.Calls())
	}
}
