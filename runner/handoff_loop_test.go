package runner

import (
	"context"
	"encoding/json"
	"errors"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

func hcall(id, name string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(`{}`)}
}

// countingTool returns a tool that counts handler invocations.
func countingTool(t *testing.T, name string, n *atomic.Int32) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { n.Add(1); return "ok", nil })
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

// pair returns A (with tool "a_tool") handing off to B (with tool "b_tool").
func pair(t *testing.T, aCount, bCount *atomic.Int32) (a, b *agent.Agent) {
	t.Helper()
	b = mustAgent(t, "B", agent.WithModel("model-b"), agent.WithInstructions("be B"), agent.WithTools(countingTool(t, "b_tool", bCount)))
	a = mustAgent(t, "A", agent.WithModel("model-a"), agent.WithInstructions("be A"),
		agent.WithTools(countingTool(t, "a_tool", aCount)), agent.WithHandoffs(agent.HandoffTo(b)))
	return a, b
}

// --- 5.1 classification ---

func TestRunSingleTurnHandoffStep(t *testing.T) {
	var n atomic.Int32
	a, _ := pair(t, &n, &n)
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))})))
	s := r.newRootState(a, "hi")
	res, err := r.runSingleTurn(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if res.kind != stepHandoff || res.handoff != mustHandoff(t, a, "transfer_to_b") || res.handoffCall.ID != "h1" || len(res.calls) != 0 {
		t.Fatalf("step = %+v", res)
	}
	if err := validateStep(res); err != nil {
		t.Fatal(err)
	}
}

func TestRunRejectsAmbiguousHandoffs(t *testing.T) {
	cRef := agent.NewRef("C")
	tests := map[string]model.Response{
		"two handoffs":        faketest.CallsResponse(hcall("h1", "transfer_to_b"), hcall("h2", "transfer_to_c")),
		"same handoff twice":  faketest.CallsResponse(hcall("h1", "transfer_to_b"), hcall("h2", "transfer_to_b")),
		"handoff then tool":   faketest.CallsResponse(hcall("h1", "transfer_to_b"), hcall("t1", "a_tool")),
		"tool then handoff":   faketest.CallsResponse(hcall("t1", "a_tool"), hcall("h1", "transfer_to_b")),
		"handoff and unknown": faketest.CallsResponse(hcall("h1", "transfer_to_b"), hcall("u1", "nope")),
	}
	for name, resp := range tests {
		var n atomic.Int32
		b := mustAgent(t, "B", agent.WithModel("m"))
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "a_tool", &n)),
			agent.WithHandoffs(agent.HandoffTo(b), agent.HandoffToRef(cRef)))
		if cRef.Agent() == nil {
			mustAgent(t, "C", agent.WithModel("m"), agent.WithRef(cRef))
		}
		fake := faketest.New(faketest.Response{Response: resp}, faketest.Response{Response: faketest.TextResponse("never")})
		res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("SECRET"))
		if !errors.Is(err, agent.ErrAmbiguousHandoff) || res != nil {
			t.Fatalf("%s: res = %v, err = %v", name, res, err)
		}
		if n.Load() != 0 || fake.Calls() != 1 {
			t.Fatalf("%s: handlers ran %d times, provider calls %d", name, n.Load(), fake.Calls())
		}
		assertNoLeak(t, err, "SECRET")
	}
}

// --- 5.2 arguments ---

func TestHandoffArguments(t *testing.T) {
	tests := []struct {
		args string
		ok   bool
	}{
		{`{}`, true},
		{` { } `, true},
		{"{\n\t}", true},
		{`{"x":1}`, false},
		{`[]`, false},
		{`null`, false},
		{`""`, false},
		{`1`, false},
	}
	for _, tt := range tests {
		b := mustAgent(t, "B", agent.WithModel("m"))
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
		call := items.FunctionCall{ID: "h1", Name: "transfer_to_b", Arguments: json.RawMessage(tt.args)}
		fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call)}, faketest.Response{Response: faketest.TextResponse("done")})
		res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
		if tt.ok {
			if err != nil || res.LastAgent != b {
				t.Errorf("%q: res = %+v, err = %v", tt.args, res, err)
			}
			continue
		}
		if !errors.Is(err, agent.ErrInvalidHandoff) || res != nil || fake.Calls() != 1 {
			t.Errorf("%q: res = %v, err = %v, calls = %d", tt.args, res, err, fake.Calls())
		}
		if err != nil {
			assertNoLeak(t, err, `"x"`)
		}
	}
}

// --- 5.3 unknown names ---

func TestRunUnknownNameWithHandoffs(t *testing.T) {
	var n atomic.Int32
	a, _ := pair(t, &n, &n)
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(hcall("u1", "transfer_to_c"))})
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, ErrToolNotFound) || errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("err = %v", err)
	}
}

// --- 5.4 text with handoff ---

func TestRunSingleTurnHandoffKeepsText(t *testing.T) {
	var n atomic.Int32
	a, _ := pair(t, &n, &n)
	before, after := "Let me transfer you.", "One moment."
	call := hcall("h1", "transfer_to_b")
	resp := model.Response{Output: []model.Output{
		{Kind: model.OutputText, Text: &before},
		{Kind: model.OutputFunctionCall, ToolCall: &call},
		{Kind: model.OutputText, Text: &after},
	}}
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: resp})))
	res, err := r.runSingleTurn(context.Background(), r.newRootState(a, "hi"))
	if err != nil {
		t.Fatal(err)
	}
	if res.kind != stepHandoff || res.output != "" || len(res.items) != 3 {
		t.Fatalf("step = %+v", res)
	}
	if res.items[0].Text != before || res.items[1].Kind != items.ItemToolCall || res.items[2].Text != after {
		t.Fatalf("items = %+v", res.items)
	}
}

// --- 6.1 validateStep ---

func TestValidateHandoffStep(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
	h := a.Handoffs()[0]
	c := hcall("h1", h.Name())
	tests := []struct {
		step stepResult
		ok   bool
	}{
		{stepResult{kind: stepHandoff, handoffCall: &c, handoff: h}, true},
		{stepResult{kind: stepHandoff}, false},
		{stepResult{kind: stepHandoff, handoffCall: &c}, false},
		{stepResult{kind: stepHandoff, handoff: h}, false},
		{stepResult{kind: stepHandoff, handoffCall: &c, handoff: h, output: "x"}, false},
		{stepResult{kind: stepHandoff, handoffCall: &c, handoff: h, calls: contStep.calls}, false},
		{stepResult{kind: stepContinue, calls: contStep.calls, handoff: h}, false},
		{stepResult{kind: stepCompleted, handoffCall: &c}, false},
	}
	for i, tt := range tests {
		err := validateStep(tt.step)
		if tt.ok != (err == nil) || (!tt.ok && !errors.Is(err, ErrInvalidStep)) {
			t.Errorf("case %d: err = %v", i, err)
		}
	}
}

// --- 6.2 loop execution ---

// handoffStep builds a valid handoff step from a's handoff named name.
func handoffStep(a *agent.Agent, id, name string, list ...items.Item) stepResult {
	c := hcall(id, name)
	list = append(list, items.Item{Kind: items.ItemToolCall, ToolCall: &c})
	return stepResult{kind: stepHandoff, handoffCall: &c, handoff: handoffView(a, name), items: list}
}

func TestLoopHandoffSwitchesAndRecords(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
	r := loopRunner(t, 3)
	s := r.newRootState(a, "hi")
	var seen []*agent.Agent
	steps := []stepResult{
		handoffStep(a, "h1", "transfer_to_b", items.Item{Kind: items.ItemAssistant, Text: "moving"}),
		{kind: stepCompleted, output: "done"},
	}
	step := func(_ context.Context, st *runState) (stepResult, error) {
		if err := st.budget.admitModelTurn(st); err != nil {
			return stepResult{}, err
		}
		seen = append(seen, st.current)
		res := steps[0]
		steps = steps[1:]
		return res, nil
	}
	res, err := r.runLoop(context.Background(), s, step, noTools)
	if err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 || seen[0] != a || seen[1] != b {
		t.Fatalf("agents per turn = %v", seen)
	}
	if res.Turns != 2 || res.AgentID != b.ID() || res.LastAgent != b || s.current != b {
		t.Fatalf("res = %+v", res)
	}
	kinds := []items.Kind{items.ItemUser, items.ItemAssistant, items.ItemToolCall, items.ItemToolResult}
	if len(s.items) != len(kinds) {
		t.Fatalf("items = %+v", s.items)
	}
	for i, k := range kinds {
		if s.items[i].Kind != k {
			t.Fatalf("item %d kind = %s, want %s", i, s.items[i].Kind, k)
		}
	}
	if tr := s.items[3].ToolResult; tr.CallID != "h1" || tr.Output != `{"assistant":"B"}` || tr.IsError {
		t.Fatalf("transfer record = %+v", tr)
	}
	if !s.invocations["h1"].completed {
		t.Fatal("handoff call not registered as completed")
	}
}

func TestLoopHandoffOnLastTurnRecordsTransfer(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
	r := loopRunner(t, 1)
	s := r.newRootState(a, "hi")
	step, calls := scriptedSteps(handoffStep(a, "h1", "transfer_to_b"))
	res, err := r.runLoop(context.Background(), s, step, noTools)
	if !errors.Is(err, ErrMaxTurnsExceeded) || res != nil || *calls != 1 {
		t.Fatalf("res = %v, err = %v, calls = %d", res, err, *calls)
	}
	if s.turn != 1 || s.current != b || len(s.items) != 3 || len(s.invocations) != 1 || !s.invocations["h1"].completed {
		t.Fatalf("state changed: turn=%d current=%s items=%d inv=%d", s.turn, s.current.Name(), len(s.items), len(s.invocations))
	}
}

func TestLoopHandoffDuplicateCallID(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
	r := loopRunner(t, 3)
	s := r.newRootState(a, "hi")
	s.acceptCall(hcall("h1", "transfer_to_b"))
	step, _ := scriptedSteps(handoffStep(a, "h1", "transfer_to_b"))
	res, err := r.runLoop(context.Background(), s, step, noTools)
	if !errors.Is(err, ErrDuplicateToolCall) || res != nil || s.current != a || len(s.items) != 1 {
		t.Fatalf("res = %v, err = %v, current = %s, items = %d", res, err, s.current.Name(), len(s.items))
	}
}

func TestLoopHandoffUnresolvedTarget(t *testing.T) {
	ref := agent.NewRef("Ghost")
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(ref)))
	r := loopRunner(t, 3)
	s := r.newRootState(a, "hi")
	step, _ := scriptedSteps(handoffStep(a, "h1", "transfer_to_ghost"))
	res, err := r.runLoop(context.Background(), s, step, noTools)
	if !errors.Is(err, agent.ErrInvalidHandoff) || res != nil || s.current != a || len(s.items) != 1 || len(s.invocations) != 0 {
		t.Fatalf("res = %v, err = %v", res, err)
	}
}

// --- 6.3 agent.Result ---

func TestRunResultLastAgent(t *testing.T) {
	var n atomic.Int32
	a, b := pair(t, &n, &n)
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("direct")})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.AgentID != a.ID() || res.LastAgent != a {
		t.Fatalf("without handoff: res = %+v, err = %v", res, err)
	}
	fake = faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
		faketest.Response{Response: faketest.TextResponse("from B")},
	)
	res, err = mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.AgentID != b.ID() || res.LastAgent != b || res.FinalOutput != "from B" || res.Turns != 2 {
		t.Fatalf("with handoff: res = %+v, err = %v", res, err)
	}
}

// mustHandoff returns the view of the handoff of a named name.
func mustHandoff(t *testing.T, a *agent.Agent, name string) agent.HandoffView {
	t.Helper()
	h, ok := a.Handoff(name)
	if !ok {
		t.Fatalf("agent %s has no handoff %s", a.Name(), name)
	}
	return h
}

// handoffView returns the view of the handoff of a named name; the zero
// view when there is none.
func handoffView(a *agent.Agent, name string) agent.HandoffView {
	h, _ := a.Handoff(name)
	return h
}
