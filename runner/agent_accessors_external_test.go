package runner_test

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// These tests exercise public Agent views and internal Runner access.

// mustExt returns v, panicking on a construction error, which fails the
// test with its stack.
func mustExt[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

type echoIn struct {
	Text string `json:"text"`
}

func echoTool(t *testing.T, opts ...tool.Option) *tool.Function {
	return mustExt(tool.FunctionOf("echo", "Echoes.",
		json.RawMessage(`{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`),
		func(_ context.Context, in echoIn) (string, error) { return in.Text, nil }, opts...))
}

func allowGuard(t *testing.T, name string) *tool.InputGuardrail {
	return mustExt(tool.NewInputGuardrail(name, func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	}))
}

type handoffArgs struct {
	Reason string `json:"reason"`
}

// configuredAgent builds an Agent with every kind of configuration the view
// returns, and counters for its callbacks.
func configuredAgent(t *testing.T, calls *sync.Map) *agent.Agent {
	count := func(name string) { v, _ := calls.LoadOrStore(name, new(int)); *v.(*int)++ }
	helper := mustExt(agent.New("helper", agent.WithModel("m")))
	at := mustExt(agent.NewAgentTool(helper,
		agent.WithAgentToolMaxTurns(3),
		agent.WithAgentToolInputGuardrails(allowGuard(t, "at_guard")),
		agent.WithAgentToolNeedsApproval(func(context.Context, tool.ApprovalInput) (bool, error) { count("approval"); return false, nil }),
		agent.WithAgentToolIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) { count("at_enabled"); return true, nil }),
		agent.WithAgentToolOutputExtractor(func(context.Context, agent.AgentToolOutputInput) (string, error) {
			count("extractor")
			return "x", nil
		}),
	))
	dest := mustExt(agent.New("dest", agent.WithModel("m")))
	h := agent.HandoffTo(dest,
		agent.WithHandoffInputFor(func(_ context.Context, _ agent.HandoffCallbackInput, a handoffArgs) error {
			count("handoff:" + a.Reason)
			return nil
		}),
		agent.WithHandoffInputFilter(func(_ context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
			count("filter")
			return in, nil
		}),
		agent.WithHandoffIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) { count("h_enabled"); return true, nil }),
	)
	return mustExt(agent.New("main",
		agent.WithModel("m"),
		agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) {
			count("instructions")
			return "be brief", nil
		}),
		agent.WithTools(echoTool(t, tool.WithInputGuardrails(allowGuard(t, "fn_guard")))),
		agent.WithAgentTools(at),
		agent.WithHandoffs(h),
		agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.5), Extra: map[string]json.RawMessage{"k": json.RawMessage(`1`)}}),
		agent.WithHooks(hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { count("hook"); return nil }}),
		agent.WithToolUseBehavior(agent.StopAtTools("echo")),
	))
}

// TestAgentAccessorsAreReadOnly changes everything the accessors return and checks that
// the Agent, as a fresh view and a Run see it, is unchanged.
func TestAgentAccessorsAreReadOnly(t *testing.T) {
	var calls sync.Map
	a := configuredAgent(t, &calls)
	v := a
	if err := v.Validate(); err != nil {
		t.Fatal(err)
	}

	// Overwrite every object and collection the view handed out.
	ts := v.Tools()
	*ts[0] = tool.Function{}
	ts[0] = nil
	ft, ok := v.Tool("echo")
	if !ok {
		t.Fatal("tool echo not found")
	}
	*ft = tool.Function{}
	ats := v.AgentTools()
	g := agentimpl.AgentToolGuards(ats[0])
	*g.In[0] = tool.InputGuardrail{}
	*ats[0] = agent.AgentTool{}
	at, ok := v.AgentTool("helper")
	if !ok {
		t.Fatal("agent tool helper not found")
	}
	*at = agent.AgentTool{}
	s := v.Settings()
	*s.Temperature = 2
	s.Extra["k"][0] = '9'
	s.Extra["new"] = json.RawMessage(`2`)
	hs := v.Handoffs()
	p := hs[0].Parameters()
	p[0] = 'X'
	hs[0] = agent.HandoffView{}
	hk := slices.Collect(agentimpl.Hooks(v))[0]
	hk.OnAgentStart = nil

	w := a
	if ft, ok := w.Tool("echo"); !ok || ft.Name() != "echo" || len(ft.Guards().In) != 1 || ft.Guards().In[0].Name() != "fn_guard" {
		t.Fatalf("tool changed: %v", ft)
	}
	if ts := w.Tools(); len(ts) != 1 || ts[0] == nil || ts[0].Name() != "echo" {
		t.Fatalf("tools changed: %v", ts)
	}
	at, _ = w.AgentTool("helper")
	if at.Name() != "helper" || agentimpl.AgentToolMaxTurns(at) != 3 || at.Target() == nil || at.Target().Name() != "helper" ||
		len(agentimpl.AgentToolGuards(at).In) != 1 || agentimpl.AgentToolGuards(at).In[0].Name() != "at_guard" {
		t.Fatalf("agent tool changed: %v %d", at.Name(), agentimpl.AgentToolMaxTurns(at))
	}
	if s := w.Settings(); *s.Temperature != 0.5 || string(s.Extra["k"]) != "1" || len(s.Extra) != 1 {
		t.Fatalf("settings changed: %v %v", *s.Temperature, s.Extra)
	}
	h, ok := w.Handoff("transfer_to_dest")
	if !ok || h.Name() != "transfer_to_dest" || h.Target().Name() != "dest" || h.TargetName() != "dest" || !h.HasTypedInput() {
		t.Fatalf("handoff changed: %+v", h)
	}
	var schema map[string]any
	if err := json.Unmarshal(h.Parameters(), &schema); err != nil || schema["type"] != "object" {
		t.Fatalf("handoff schema changed: %s %v", h.Parameters(), err)
	}
	if sets := slices.Collect(agentimpl.Hooks(w)); len(sets) != 1 || sets[0].OnAgentStart == nil {
		t.Fatal("hooks changed")
	}

	// The Agent still runs: the tool call is prepared from the registered
	// tool, and StopAtTools ends the Run with its result.
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(items.FunctionCall{ID: "c1", Name: "echo", Arguments: json.RawMessage(`{"text":"hi"}`)})})
	r := mustExt(runner.New(runner.WithProvider(fake)))
	res, err := r.Run(context.Background(), a, items.UserMessage("go"))
	if err != nil || res.FinalOutput != "hi" {
		t.Fatalf("run after changes: %v %v", res, err)
	}
}

// TestAgentAccessorsShareCallbacks checks that the callbacks the accessors return are
// the registered functions, which the engine calls itself.
func TestAgentAccessorsShareCallbacks(t *testing.T) {
	var calls sync.Map
	a := configuredAgent(t, &calls)
	v := a
	ctx := context.Background()
	if text, err := v.InstructionsFunc()(ctx, agent.InstructionsInput{}); err != nil || text != "be brief" {
		t.Fatalf("instructions: %q %v", text, err)
	}
	at, _ := v.AgentTool("helper")
	_, _ = agentimpl.AgentToolApproval(at)(ctx, tool.ApprovalInput{})
	_, _ = agentimpl.AgentToolIsEnabled(at)(ctx, tool.IsEnabledInput{})
	_, _ = agentimpl.AgentToolExtractor(at)(ctx, agent.AgentToolOutputInput{})
	h, _ := v.Handoff("transfer_to_dest")
	call := items.FunctionCall{ID: "h1", Name: h.Name(), Arguments: json.RawMessage(`{"reason":"why"}`)}
	args, err := h.DecodeArgs(&call)
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Callback()(ctx, agent.HandoffCallbackInput{}, args); err != nil {
		t.Fatal(err)
	}
	_, _ = h.Filter()(ctx, agent.HandoffInputData{})
	_, _ = h.IsEnabled()(ctx, tool.IsEnabledInput{})
	_ = slices.Collect(agentimpl.Hooks(v))[0].OnAgentStart(ctx, hooks.AgentStartInfo{})
	for _, name := range []string{"instructions", "approval", "at_enabled", "extractor", "handoff:why", "filter", "h_enabled", "hook"} {
		if n, ok := calls.Load(name); !ok || *n.(*int) != 1 {
			t.Errorf("callback %s was not the registered function", name)
		}
	}
	if !agentimpl.HasEnablement(v) {
		t.Error("HasEnablement = false")
	}
	bad := items.FunctionCall{ID: "h2", Name: h.Name(), Arguments: json.RawMessage(`{"reason":1}`)}
	if _, err := h.DecodeArgs(&bad); !errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("DecodeArgs(bad) = %v", err)
	}
	if _, err := agentimpl.DecodeAgentToolArguments(json.RawMessage(`{"input":1}`)); !errors.Is(err, tool.ErrArguments) {
		t.Fatalf("DecodeAgentToolArguments(bad) = %v", err)
	}
	if in, err := agentimpl.DecodeAgentToolArguments(json.RawMessage(`{"input":"task"}`)); err != nil || in != "task" {
		t.Fatalf("DecodeAgentToolArguments = %q %v", in, err)
	}
}

func TestAgentAccessorsToolUseBehavior(t *testing.T) {
	results := []agent.ToolCallResult{
		{Call: items.FunctionCall{ID: "1", Name: "a"}, Result: items.FunctionResult{CallID: "1", Output: "e", IsError: true}},
		{Call: items.FunctionCall{ID: "2", Name: "a"}, Result: items.FunctionResult{CallID: "2", Output: "A"}},
		{Call: items.FunctionCall{ID: "3", Name: "b"}, Result: items.FunctionResult{CallID: "3", Output: "B"}},
	}
	fn := func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
		return agent.ToolUseDecision{}, nil
	}
	for _, tt := range []struct {
		name string
		b    agent.ToolUseBehavior
		want string
		fn   bool
	}{
		{"run again", agent.RunLLMAgain(), "", false},
		{"first", agent.StopOnFirstTool(), "A", false},
		{"at b", agent.StopAtTools("b"), "B", false},
		{"function", agent.ToolsToFinalOutput(fn), "", true},
	} {
		r, ok := agentimpl.PickToolResult(tt.b, results)
		if ok != (tt.want != "") || r.Result.Output != tt.want || (agentimpl.ToolUseFunc(tt.b) != nil) != tt.fn {
			t.Errorf("%s: Pick = %q %v, Func set = %v", tt.name, r.Result.Output, ok, agentimpl.ToolUseFunc(tt.b) != nil)
		}
	}
	if _, ok := agentimpl.PickToolResult(agent.StopAtTools("c"), results); ok {
		t.Error("StopAtTools(c) picked a result")
	}
}

func TestAgentAccessorsValidate(t *testing.T) {
	var nilAgent *agent.Agent
	if err := nilAgent.Validate(); !errors.Is(err, agent.ErrInvalid) {
		t.Fatalf("nil agent: %v", err)
	}
	if err := (&agent.Agent{}).Validate(); !errors.Is(err, agent.ErrInvalid) {
		t.Fatalf("zero agent: %v", err)
	}
}

// TestAgentAccessorsAgentRefGraph builds a cycle through AgentRefs and reads it
// through views, also while the refs are bound concurrently.
func TestAgentAccessorsAgentRefGraph(t *testing.T) {
	refA, refB := agent.NewRef("A"), agent.NewRef("B")
	toolB := mustExt(agent.NewAgentToolRef(refB))
	a := mustExt(agent.New("A", agent.WithModel("m"), agent.WithRef(refA),
		agent.WithHandoffs(agent.HandoffToRef(refB)), agent.WithAgentTools(toolB)))

	va := a
	h := va.Handoffs()[0]
	at := va.AgentTools()[0]
	if h.Target() != nil || h.TargetName() != "B" || at.Target() != nil || at.TargetName() != "B" {
		t.Fatalf("unbound: %v %q %v %q", h.Target(), h.TargetName(), at.Target(), at.TargetName())
	}

	var wg sync.WaitGroup
	seen := make([]*agent.Agent, 8)
	for i := range seen {
		wg.Add(1)
		go func() {
			defer wg.Done()
			// Once the ref is bound, every later read returns that Agent.
			for {
				ht, tt := h.Target(), at.Target()
				if ht != nil && tt != nil {
					if ht != tt {
						t.Error("handoff and agent tool resolved different Agents")
					}
					seen[i] = ht
					return
				}
			}
		}()
	}
	b := mustExt(agent.New("B", agent.WithModel("m"), agent.WithRef(refB),
		agent.WithHandoffs(agent.HandoffToRef(refA))))
	wg.Wait()
	for i, s := range seen {
		if s != b {
			t.Fatalf("reader %d saw %v, want B", i, s)
		}
	}
	back, ok := b.Handoff("transfer_to_a")
	if !ok || back.Target() != a {
		t.Fatalf("cycle back to A: %v", back.Target())
	}
	if va.Handoffs()[0].Target().Handoffs()[0].Target() != a {
		t.Fatal("cycle does not close")
	}
}

// TestResultConstructor checks the result constructor from outside the
// package: the history is copied in, read as copies, and validated.
func TestResultConstructor(t *testing.T) {
	hist := []items.Item{
		{Kind: items.ItemUser, Text: "earlier"},
		{Kind: items.ItemAssistant, Text: "reply"},
		{Kind: items.ItemUser, Content: &items.UserContent{Parts: []items.ContentPart{items.ImageData("image/png", []byte{1, 2})}}},
		{Kind: items.ItemAssistant, Text: "answer"},
	}
	type out struct{ N int }
	res, err := agentimpl.NewResult(agent.Result{FinalOutput: "answer", FinalOutputValue: &out{N: 1}}, hist, 2)
	if err != nil {
		t.Fatal(err)
	}
	// The caller keeps its slice: changing it does not change the result.
	hist[0].Text = "caller's"
	hist[2].Content.Parts[0].Data[0] = 7
	if v, err := agent.FinalOutputAs[*out](res); err != nil || v.N != 1 {
		t.Fatalf("FinalOutputAs = %v %v", v, err)
	}
	got := res.History()
	if len(got) != 4 || len(res.NewItems()) != 1 || res.NewItems()[0].Text != "answer" {
		t.Fatalf("history %d items, new items %v", len(got), res.NewItems())
	}
	got[2].Content.Parts[0].Data[0] = 9
	got[0].Text = "changed"
	if again := res.History(); again[2].Content.Parts[0].Data[0] != 1 || again[0].Text != "earlier" {
		t.Fatal("History returned shared data")
	}

	// An agent.Result value that already had a history gets the new one.
	fields := *res
	fields.FinalOutputValue = &out{N: 2}
	again, err := agentimpl.NewResult(fields, []items.Item{{Kind: items.ItemUser, Text: "other"}, {Kind: items.ItemAssistant, Text: "reply"}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if h := again.History(); len(h) != 2 || h[0].Text != "other" || len(res.History()) != 4 {
		t.Fatalf("replaced history = %v", h)
	}
	if v, _ := agent.FinalOutputAs[*out](res); v.N != 1 {
		t.Fatal("the second result changed the first one's value")
	}
	if empty, err := agentimpl.NewResult(agent.Result{}, nil, 5); err != nil || empty.History() != nil || empty.NewItems() != nil {
		t.Fatalf("nil history: %v %v", empty, err)
	}
	for _, input := range []int{-1, 4} {
		if r, err := agentimpl.NewResult(agent.Result{}, hist, input); !errors.Is(err, agent.ErrInvalid) || r != nil {
			t.Errorf("input %d: %v %v", input, r, err)
		}
	}
}
