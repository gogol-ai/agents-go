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
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
)

// Runner-level tests for reasoning, refusal, and provider items.

func TestRunReasoningWithFinalText(t *testing.T) {
	fake := faketest.New(resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1", "thought"), faketest.TextOutput("m1", "hi"), faketest.ReasoningOutput("rs2"))))
	a := mustAgent(t, "A", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(fake))
	state := r.newRootState(a, "q")
	res, err := r.run(context.Background(), state)
	if err != nil || res.FinalOutput != "hi" || res.FinalOutputValue != "hi" {
		t.Fatalf("res %+v err %v", res, err)
	}
	if got := kinds(state.items); got != "u:q rs:rs1 a:hi rs:rs2" {
		t.Fatalf("items = %s", got)
	}
	if state.items[2].ID != "m1" || state.items[1].Reasoning.Summary[0] != "thought" {
		t.Fatalf("items = %+v", state.items)
	}
}

func TestRunProviderItemWithToolCallCarriesIDs(t *testing.T) {
	var runs atomic.Int32
	fake := faketest.New(
		resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.ProviderOutput("ws1", "web_search_call", `{"name":"c_tool"}`),
			faketest.CallOutput("fc1", call("c1", "tool", `{}`)))),
		resp(faketest.ResponseOf(faketest.TextOutput("m1", "done"))),
	)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	res, err := runWith(t, fake, a, "q")
	if err != nil || res.FinalOutput != "done" || runs.Load() != 1 {
		t.Fatalf("res %+v err %v runs %d", res, err, runs.Load())
	}
	reqs := fake.Requests()
	list := reqs[1].Items
	if got := kinds(list); got != "u:q rs:rs1 p:web_search_call c:c1 r:c1" {
		t.Fatalf("second request = %s", got)
	}
	if list[1].ID != "rs1" || list[2].ID != "ws1" || list[3].ID != "fc1" ||
		string(list[1].Reasoning.Data) != `{"enc":"abc"}` || string(list[2].Provider.Data) != `{"name":"c_tool"}` {
		t.Fatalf("second request items = %+v", list)
	}
}

func TestProviderItemNamingToolDoesNotRunIt(t *testing.T) {
	var runs atomic.Int32
	fake := faketest.New(resp(faketest.ResponseOf(
		faketest.ProviderOutput("x", "function_call", `{"name":"tool","call_id":"c9","arguments":"{}"}`), faketest.TextOutput("", "ok"))))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	if res, err := runWith(t, fake, a, "q"); err != nil || res.FinalOutput != "ok" || runs.Load() != 0 {
		t.Fatalf("res %+v err %v runs %d", res, err, runs.Load())
	}
}

func TestRunRefusalFinal(t *testing.T) {
	var agentEnd, guard atomic.Int32
	out := outputGuard(t, "g", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		guard.Add(1)
		return guardrail.Result{}, nil
	})
	hooks := hooks.Hooks{OnAgentEnd: func(context.Context, hooks.AgentEndInfo) error { agentEnd.Add(1); return nil }}
	for _, structured := range []bool{false, true} {
		var a *agent.Agent
		if structured {
			a = structuredAgent(t, "A")
		} else {
			a = mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(out))
		}
		fake := faketest.New(resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.RefusalOutput("m1", "SECRET-NO"))))
		r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks))
		state := r.newRootState(a, "q")
		res, err := r.run(context.Background(), state)
		var re *RefusalError
		if res != nil || !errors.As(err, &re) || re.Refusal != "SECRET-NO" || !errors.Is(err, ErrModelRefusal) {
			t.Fatalf("structured=%v: res %v err %v", structured, res, err)
		}
		if errors.Is(err, model.ErrInvalidResponse) || strings.Contains(err.Error(), "SECRET") {
			t.Fatalf("structured=%v: err = %v", structured, err)
		}
		if got := kinds(state.items); got != "u:q" {
			t.Fatalf("structured=%v: items = %s", structured, got)
		}
	}
	if agentEnd.Load() != 0 || guard.Load() != 0 {
		t.Fatalf("agent end %d, guardrail %d", agentEnd.Load(), guard.Load())
	}

	// A Session-backed Run commits nothing.
	s := session.NewMemory()
	r := mustRunner(t, WithProvider(faketest.New(resp(faketest.ResponseOf(faketest.RefusalOutput("", "no"))))))
	if _, err := runSession(t, r, s, mustAgent(t, "A", agent.WithModel("m")), "q"); !errors.Is(err, ErrModelRefusal) {
		t.Fatalf("err = %v", err)
	}
	if h, _ := s.Load(context.Background()); len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("refusal committed: %+v", h)
	}
}

func TestRunRefusalWithToolCall(t *testing.T) {
	var runs atomic.Int32
	fake := faketest.New(
		resp(faketest.ResponseOf(faketest.RefusalOutput("m1", "partly no"), faketest.CallOutput("", call("c1", "tool", `{}`)))),
		text("done"),
	)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	if res, err := runWith(t, fake, a, "q"); err != nil || res.FinalOutput != "done" || runs.Load() != 1 {
		t.Fatalf("res %+v err %v", res, err)
	}
	list := fake.Requests()[1].Items
	if got := kinds(list); got != "u:q rf:partly no c:c1 r:c1" || list[1].ID != "m1" {
		t.Fatalf("second request = %s", got)
	}
}

func TestRejectedFinalWithReasoningRecordsNothing(t *testing.T) {
	trip := outputGuard(t, "trip", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: true}, nil
	})
	cases := map[string]struct {
		a    *agent.Agent
		resp model.Response
	}{
		"structured": {structuredAgent(t, "S"), faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.ProviderOutput("p", "t", `{}`), faketest.TextOutput("", "not json"))},
		"guardrail":  {mustAgent(t, "G", agent.WithModel("m"), agent.WithOutputGuardrails(trip)), faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.TextOutput("", "x"))},
	}
	for name, c := range cases {
		r := mustRunner(t, WithProvider(faketest.New(resp(c.resp))))
		state := r.newRootState(c.a, "q")
		if _, err := r.run(context.Background(), state); err == nil {
			t.Fatalf("%s: run succeeded", name)
		}
		if got := kinds(state.items); got != "u:q" {
			t.Fatalf("%s: items = %s", name, got)
		}
	}
}

func TestReasoningOnlyResponseFails(t *testing.T) {
	fake := faketest.New(resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1"))))
	a := mustAgent(t, "A", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(fake))
	state := r.newRootState(a, "q")
	if _, err := r.run(context.Background(), state); !errors.Is(err, model.ErrInvalidResponse) || kinds(state.items) != "u:q" {
		t.Fatalf("err %v items %s", err, kinds(state.items))
	}
}

func TestLLMEndHookResponseIsolatedFromHistory(t *testing.T) {
	hooks := hooks.Hooks{OnLLMEnd: func(_ context.Context, info hooks.LLMEndInfo) error {
		for _, o := range info.Response.Output {
			if o.Reasoning != nil {
				o.Reasoning.Summary[0] = "MUT"
				o.Reasoning.Data[2] = 'X'
			}
			if o.Provider != nil {
				o.Provider.Data[2] = 'X'
			}
		}
		return nil
	}}
	fake := faketest.New(
		resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1", "s"), faketest.ProviderOutput("ws1", "t", `{"a":1}`), faketest.CallOutput("", call("c1", "tool", `{}`)))),
		text("done"),
	)
	var runs atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	if _, err := runWith(t, fake, a, "q", WithRunHooks(hooks)); err != nil {
		t.Fatal(err)
	}
	list := fake.Requests()[1].Items
	if list[1].Reasoning.Summary[0] != "s" || string(list[1].Reasoning.Data) != `{"enc":"abc"}` || string(list[2].Provider.Data) != `{"a":1}` {
		t.Fatalf("hook mutation reached history: %+v %+v", *list[1].Reasoning, *list[2].Provider)
	}
}

func TestProviderMutatingRequestItemsIsIsolated(t *testing.T) {
	n := 0
	var second []items.Item
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		n++
		switch n {
		case 1:
			return faketest.ResponseOf(faketest.ReasoningOutput("rs1", "s"), faketest.ProviderOutput("ws1", "t", `{"a":1}`), faketest.CallOutput("", call("c1", "tool", `{}`))), nil
		case 2:
			req.Items[1].Reasoning.Data[2] = 'X'
			req.Items[1].Reasoning.Summary[0] = "X"
			req.Items[2].Provider.Data[2] = 'X'
			return faketest.ResponseOf(faketest.CallOutput("", call("c2", "tool", `{}`))), nil
		default:
			second = items.Clone(req.Items)
			return faketest.TextResponse("done"), nil
		}
	})
	var runs atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	if _, err := runWith(t, fake, a, "q"); err != nil {
		t.Fatal(err)
	}
	if second[1].Reasoning.Summary[0] != "s" || string(second[1].Reasoning.Data) != `{"enc":"abc"}` || string(second[2].Provider.Data) != `{"a":1}` {
		t.Fatalf("provider mutation reached history: %+v %+v", *second[1].Reasoning, *second[2].Provider)
	}
}

// --- nested AgentTool refusal ---

func TestAgentToolRefusal(t *testing.T) {
	for name, policy := range policies {
		t.Run(name, func(t *testing.T) {
			f := newFamily(t)
			fake := routedProvider(map[string][]faketest.Response{
				"p": {calls(call("p1", "ask_c", `{"input":"x"}`)), text("parent done")},
				"c": {resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.RefusalOutput("", "SECRET-CHILD-NO")))},
			})
			res, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if policy == AbortExecution {
				var re *RefusalError
				if res != nil || !errors.Is(err, ErrModelRefusal) || !errors.Is(err, ErrAgentToolFailed) ||
					!errors.As(err, &re) || re.Refusal != "SECRET-CHILD-NO" || strings.Contains(err.Error(), "SECRET") {
					t.Fatalf("res %v err %v", res, err)
				}
				return
			}
			if err != nil || res.FinalOutput != "parent done" {
				t.Fatalf("res %+v err %v", res, err)
			}
			list := requestsFor(fake, "p")[1].Items
			last := list[len(list)-1]
			if last.Kind != items.ItemToolResult || !last.ToolResult.IsError || strings.Contains(last.ToolResult.Output, "SECRET") {
				t.Fatalf("tool result = %+v", last.ToolResult)
			}
		})
	}
}

// --- streaming ---

func TestStreamReasoningItemEvents(t *testing.T) {
	deltas := []model.StreamEvent{
		{Kind: model.StreamReasoningSummaryDelta, Delta: "thin"},
		{Kind: model.StreamReasoningSummaryDelta, Delta: "king"},
		{Kind: model.StreamTextDelta, OutputIndex: 1, Delta: "hi"},
	}
	f := faketest.NewStreaming(faketest.Stream{Deltas: deltas, Response: faketest.ResponseOf(faketest.ReasoningOutput("rs1", "thinking"), faketest.TextOutput("m1", "hi"))})
	r := mustRunner(t, WithProvider(f))
	evs := collect(mustStream(t, r, mustAgent(t, "A", agent.WithModel("m")), "q"))
	assertOrder(t, evs, "agent:A", "raw:thin", "raw:king", "raw:hi",
		"item:reasoning_item_created:rs1", "item:message_output_created:hi", "finished:hi")
	if it := itemEvents(evs); it[0].Reasoning.Summary[0] != "thinking" || it[1].ID != "m1" {
		t.Fatalf("items = %+v", it)
	}
}

func TestStreamProviderItemWithToolCall(t *testing.T) {
	var runs atomic.Int32
	f := faketest.NewStreaming(
		faketest.Stream{Response: faketest.ResponseOf(faketest.ProviderOutput("ws1", "web_search_call", `{}`), faketest.ReasoningOutput("rs1"), faketest.CallOutput("", call("c1", "tool", `{}`)))},
		faketest.TextStream("done"),
	)
	r := mustRunner(t, WithProvider(f))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	evs := collect(mustStream(t, r, a, "q"))
	assertOrder(t, evs, "agent:A", "item:provider_item_created:web_search_call", "item:reasoning_item_created:rs1",
		"item:tool_called:c1:function", "item:tool_output:c1:function", "raw:done", "item:message_output_created:done", "finished:done")
}

func TestStreamRejectedFinalWithReasoning(t *testing.T) {
	f := faketest.NewStreaming(faketest.Stream{Response: faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.TextOutput("", "not json"))})
	r := mustRunner(t, WithProvider(f))
	evs := collect(mustStream(t, r, structuredAgent(t, "S"), "q"))
	assertOrder(t, evs, "agent:S", "finished:error")
}

func TestStreamRefusal(t *testing.T) {
	f := faketest.NewStreaming(faketest.Stream{
		Deltas:   []model.StreamEvent{{Kind: model.StreamReasoningSummaryDelta, Delta: "r"}},
		Response: faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.RefusalOutput("", "no")),
	})
	r := mustRunner(t, WithProvider(f))
	evs := collect(mustStream(t, r, mustAgent(t, "A", agent.WithModel("m")), "q"))
	assertOrder(t, evs, "agent:A", "raw:r", "finished:error")
	if fin := evs[len(evs)-1].(RunFinishedEvent); !errors.Is(fin.Err, ErrModelRefusal) {
		t.Fatalf("finished err = %v", fin.Err)
	}
}

// --- sessions ---

func TestSessionCommitsAndReplaysNewKinds(t *testing.T) {
	var runs atomic.Int32
	fake := faketest.New(
		resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.ProviderOutput("ws1", "web_search_call", `{}`),
			faketest.RefusalOutput("rf1", "partly"), faketest.CallOutput("fc1", call("c1", "tool", `{}`)))),
		resp(faketest.ResponseOf(faketest.ReasoningOutput("rs2"), faketest.TextOutput("m1", "first"))),
		text("second"),
	)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "tool", &runs)))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	if _, err := runSession(t, r, s, a, "q1"); err != nil {
		t.Fatal(err)
	}
	h, _ := s.Load(context.Background())
	want := "u:q1 rs:rs1 p:web_search_call rf:partly c:c1 r:c1 rs:rs2 a:first"
	if got := kinds(h.Items); got != want {
		t.Fatalf("committed = %s", got)
	}
	ids := []string{"", "rs1", "ws1", "rf1", "fc1", "", "rs2", "m1"}
	for i, it := range h.Items {
		if it.ID != ids[i] {
			t.Fatalf("item %d ID %q, want %q", i, it.ID, ids[i])
		}
	}
	if _, err := runSession(t, r, s, a, "q2"); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	replayed := reqs[2].Items
	if got := kinds(replayed); got != want+" u:q2" {
		t.Fatalf("replayed = %s", got)
	}
	for i := range h.Items {
		if replayed[i].ID != ids[i] {
			t.Fatalf("replayed item %d ID %q", i, replayed[i].ID)
		}
	}
}

func TestSessionNotCommittedOnFailureWithReasoning(t *testing.T) {
	s := session.NewMemory()
	r := mustRunner(t, WithProvider(faketest.New(resp(faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.TextOutput("", "bad"))))))
	if _, err := runSession(t, r, s, structuredAgent(t, "S"), "q"); !errors.Is(err, output.ErrInvalidFinal) {
		t.Fatalf("err = %v", err)
	}
	if h, _ := s.Load(context.Background()); len(h.Items) != 0 {
		t.Fatalf("committed %s", kinds(h.Items))
	}
}

// unknownKindSession hands back history holding an item of a kind the SDK
// does not define.
type unknownKindSession struct{ *session.Memory }

func (u unknownKindSession) Load(ctx context.Context) (session.History, error) {
	h, err := u.Memory.Load(ctx)
	h.Items = append(h.Items, items.Item{Kind: "computer_call"})
	return h, err
}

func TestSessionUnknownLoadedKindFailsBeforeModel(t *testing.T) {
	fake := faketest.New(text("x"))
	r := mustRunner(t, WithProvider(fake))
	_, err := runSession(t, r, unknownKindSession{session.NewMemory()}, mustAgent(t, "A", agent.WithModel("m")), "q")
	if !errors.Is(err, session.ErrInvalidHistory) || fake.Calls() != 0 {
		t.Fatalf("err %v calls %d", err, fake.Calls())
	}
}
