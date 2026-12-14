package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/runinfo"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// cyclicPair returns A and B that hand off to each other, each with one tool.
func cyclicPair(t *testing.T, aCount, bCount *atomic.Int32) (a, b *agent.Agent) {
	t.Helper()
	bRef := agent.NewRef("B")
	a = mustAgent(t, "A", agent.WithModel("model-a"), agent.WithInstructions("SECRET-A"),
		agent.WithTools(countingTool(t, "a_tool", aCount)), agent.WithHandoffs(agent.HandoffToRef(bRef)))
	b = mustAgent(t, "B", agent.WithModel("model-b"), agent.WithInstructions("SECRET-B"), agent.WithRef(bRef),
		agent.WithTools(countingTool(t, "b_tool", bCount)), agent.WithHandoffs(agent.HandoffTo(a)))
	return a, b
}

func toolNames(defs []model.ToolDefinition) []string {
	out := make([]string, len(defs))
	for i, d := range defs {
		out[i] = d.Name
	}
	return out
}

// --- 7.1 successful handoff ---

func TestRunHandoffEndToEnd(t *testing.T) {
	var aN, bN atomic.Int32
	a, b := cyclicPair(t, &aN, &bN)
	note := "Transferring."
	hc := hcall("h1", "transfer_to_b")
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("t1", "a_tool"))},
		faketest.Response{Response: model.Response{Output: []model.Output{
			{Kind: model.OutputText, Text: &note},
			{Kind: model.OutputFunctionCall, ToolCall: &hc},
		}}},
		faketest.Response{Response: faketest.CallsResponse(hcall("t2", "b_tool"))},
		faketest.Response{Response: faketest.TextResponse("done by B")},
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("help"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done by B" || res.LastAgent != b || res.AgentID != b.ID() || res.Turns != 4 {
		t.Fatalf("res = %+v", res)
	}
	if aN.Load() != 1 || bN.Load() != 1 {
		t.Fatalf("tool runs: a=%d b=%d", aN.Load(), bN.Load())
	}

	reqs := fake.Requests()
	if len(reqs) != 4 {
		t.Fatalf("requests = %d", len(reqs))
	}
	for i, want := range []struct{ model, instr, tools string }{
		{"model-a", "SECRET-A", "[a_tool transfer_to_b]"},
		{"model-a", "SECRET-A", "[a_tool transfer_to_b]"},
		{"model-b", "SECRET-B", "[b_tool transfer_to_a]"},
		{"model-b", "SECRET-B", "[b_tool transfer_to_a]"},
	} {
		r := reqs[i]
		if r.Model != want.model || r.Instructions != want.instr || fmt.Sprint(toolNames(r.Tools)) != want.tools {
			t.Errorf("request %d: model=%s instr=%s tools=%v", i, r.Model, r.Instructions, toolNames(r.Tools))
		}
	}

	// Destination's first request: full history, then the correlated transfer.
	list := reqs[2].Items
	want := []items.Kind{items.ItemUser, items.ItemToolCall, items.ItemToolResult, items.ItemAssistant, items.ItemToolCall, items.ItemToolResult}
	if len(list) != len(want) {
		t.Fatalf("history = %+v", list)
	}
	for i, k := range want {
		if list[i].Kind != k {
			t.Fatalf("item %d = %s, want %s", i, list[i].Kind, k)
		}
	}
	if list[0].Text != "help" || list[1].ToolCall.ID != "t1" || list[3].Text != note ||
		list[4].ToolCall.ID != "h1" || list[4].ToolCall.Name != "transfer_to_b" ||
		list[5].ToolResult.CallID != "h1" || list[5].ToolResult.Output != `{"assistant":"B"}` {
		t.Fatalf("history = %+v", list)
	}
}

func TestRunDestinationRejectsSourceTool(t *testing.T) {
	var aN, bN atomic.Int32
	a, _ := cyclicPair(t, &aN, &bN)
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
		faketest.Response{Response: faketest.CallsResponse(hcall("t1", "a_tool"))},
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, ErrToolNotFound) || res != nil || aN.Load() != 0 {
		t.Fatalf("res = %v, err = %v, a_tool runs = %d", res, err, aN.Load())
	}
}

func TestRunHandoffAgentsUnchanged(t *testing.T) {
	var aN, bN atomic.Int32
	a, b := cyclicPair(t, &aN, &bN)
	snapA, snapB := snapshot(a), snapshot(b)
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
		faketest.Response{Response: faketest.TextResponse("ok")},
	)
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if snapshot(a) != snapA || snapshot(b) != snapB {
		t.Fatal("agent configuration changed during run")
	}
}

// --- 7.2 budget ---

func TestRunHandoffBudget(t *testing.T) {
	var aN, bN atomic.Int32
	a, b := cyclicPair(t, &aN, &bN)

	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
		faketest.Response{Response: faketest.TextResponse("B done")},
	)
	res, err := mustRunner(t, WithProvider(fake), WithMaxTurns(2)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.Turns != 2 || res.LastAgent != b {
		t.Fatalf("within budget: res = %+v, err = %v", res, err)
	}

	fake = faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
		faketest.Response{Response: faketest.TextResponse("never")},
	)
	res, err = mustRunner(t, WithProvider(fake), WithMaxTurns(1)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, ErrMaxTurnsExceeded) || res != nil || fake.Calls() != 1 {
		t.Fatalf("last turn: res = %v, err = %v, calls = %d", res, err, fake.Calls())
	}
}

func TestRunHandoffPingPong(t *testing.T) {
	var aN, bN atomic.Int32
	a, _ := cyclicPair(t, &aN, &bN)
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		to := "transfer_to_b"
		if req.Model == "model-b" {
			to = "transfer_to_a"
		}
		return faketest.CallsResponse(hcall(fmt.Sprintf("h%d", len(req.Items)), to)), nil
	})
	res, err := mustRunner(t, WithProvider(fake), WithMaxTurns(5)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, ErrMaxTurnsExceeded) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	reqs := fake.Requests()
	if len(reqs) != 5 {
		t.Fatalf("model calls = %d, want 5", len(reqs))
	}
	for i, r := range reqs {
		if want := []string{"model-a", "model-b"}[i%2]; r.Model != want {
			t.Fatalf("turn %d model = %s, want %s", i, r.Model, want)
		}
	}
}

// --- 7.3 failure paths ---

func TestRunHandoffFailures(t *testing.T) {
	const secret = "SECRET-INPUT"
	secretArgs := json.RawMessage(`{"note":"SECRET-ARG"}`)
	tests := map[string]struct {
		responses []faketest.Response
		want      error
		calls     int
	}{
		"ambiguous two handoffs": {
			responses: []faketest.Response{{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"), hcall("h2", "transfer_to_b"))}},
			want:      agent.ErrAmbiguousHandoff, calls: 1,
		},
		"ambiguous with tool": {
			responses: []faketest.Response{{Response: faketest.CallsResponse(hcall("t1", "a_tool"), hcall("h1", "transfer_to_b"))}},
			want:      agent.ErrAmbiguousHandoff, calls: 1,
		},
		"malformed arguments": {
			responses: []faketest.Response{{Response: faketest.CallsResponse(items.FunctionCall{ID: "h1", Name: "transfer_to_b", Arguments: secretArgs})}},
			want:      agent.ErrInvalidHandoff, calls: 1,
		},
		"tool call ID reused by destination": {
			responses: []faketest.Response{
				{Response: faketest.CallsResponse(hcall("x", "a_tool"))},
				{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
				{Response: faketest.CallsResponse(hcall("x", "b_tool"))},
			},
			want: ErrDuplicateToolCall, calls: 3,
		},
		"handoff reuses tool call ID": {
			responses: []faketest.Response{
				{Response: faketest.CallsResponse(hcall("x", "a_tool"))},
				{Response: faketest.CallsResponse(hcall("x", "transfer_to_b"))},
			},
			want: ErrDuplicateToolCall, calls: 2,
		},
		"handoff call ID reused after return": {
			responses: []faketest.Response{
				{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
				{Response: faketest.CallsResponse(hcall("h1", "transfer_to_a"))},
			},
			want: ErrDuplicateToolCall, calls: 2,
		},
	}
	for name, tt := range tests {
		var aN, bN atomic.Int32
		a, _ := cyclicPair(t, &aN, &bN)
		fake := faketest.New(append(tt.responses, faketest.Response{Response: faketest.TextResponse("never")})...)
		res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage(secret))
		if !errors.Is(err, tt.want) || res != nil {
			t.Errorf("%s: res = %v, err = %v, want %v", name, res, err, tt.want)
			continue
		}
		if fake.Calls() != tt.calls {
			t.Errorf("%s: provider calls = %d, want %d", name, fake.Calls(), tt.calls)
		}
		if bN.Load() != 0 {
			t.Errorf("%s: destination tool ran", name)
		}
		if tt.want == agent.ErrAmbiguousHandoff && aN.Load() != 0 {
			t.Errorf("%s: tool ran for an ambiguous response", name)
		}
		assertNoLeak(t, err, secret, "SECRET-A", "SECRET-B", "SECRET-ARG")
	}
}

func TestRunCancelledAfterHandoff(t *testing.T) {
	var aN, bN atomic.Int32
	a, b := cyclicPair(t, &aN, &bN)
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(hcall("h1", "transfer_to_b"))},
		faketest.Response{Response: faketest.TextResponse("never")},
	)
	r := mustRunner(t, WithProvider(fake))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// Cancel once the real turn has classified the handoff, before the loop
	// accepts it and before the destination is invoked.
	step := func(ctx context.Context, s *runState) (stepResult, error) {
		res, err := r.runSingleTurn(ctx, s)
		cancel()
		return res, err
	}
	s := r.newRootState(a, "hi")
	res, err := r.runLoop(ctx, s, step, r.runTools)
	if !errors.Is(err, context.Canceled) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if fake.Calls() != 1 {
		t.Fatalf("destination model invoked: calls = %d", fake.Calls())
	}
	if s.current != b {
		t.Fatal("handoff was not accepted before cancellation was observed")
	}
}

// --- 7.4 concurrency ---

func TestRunConcurrentHandoffs(t *testing.T) {
	var aN, bN atomic.Int32
	a, b := cyclicPair(t, &aN, &bN)
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		in := req.Items[0].Text
		switch {
		case req.Model == "model-a" && len(req.Items) == 1:
			return faketest.CallsResponse(hcall("go-"+in, "transfer_to_b")), nil
		case req.Model == "model-b" && len(req.Items) == 3:
			return faketest.CallsResponse(hcall("back-"+in, "transfer_to_a")), nil
		case req.Model == "model-a" && len(req.Items) == 5:
			return faketest.CallsResponse(hcall("again-"+in, "transfer_to_b")), nil
		default:
			return faketest.TextResponse(in + "@" + req.Model), nil
		}
	})
	r := mustRunner(t, WithProvider(fake))

	const n = 48
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			start := a
			if i%2 == 1 {
				start = b
			}
			in := fmt.Sprintf("in%d", i)
			res, err := r.Run(context.Background(), start, items.UserMessage(in))
			if err != nil {
				t.Errorf("run %d: %v", i, err)
				return
			}
			var wantAgent *agent.Agent
			var wantTurns int
			if start == a {
				wantAgent, wantTurns = b, 4 // A→B→A→B, then B answers
			} else {
				wantAgent, wantTurns = b, 1 // B answers directly
			}
			if res.LastAgent != wantAgent || res.Turns != wantTurns || res.FinalOutput != in+"@"+wantAgent.Model() {
				t.Errorf("run %d: %+v", i, res)
			}
		}()
	}
	wg.Wait()

	for _, req := range fake.Requests() {
		in := req.Items[0].Text
		for _, it := range req.Items[1:] {
			var id string
			switch it.Kind {
			case items.ItemToolCall:
				id = it.ToolCall.ID
			case items.ItemToolResult:
				id = it.ToolResult.CallID
			}
			if id != "go-"+in && id != "back-"+in && id != "again-"+in {
				t.Fatalf("history mixed across runs: input %s has call %s", in, id)
			}
		}
	}
}

// agentSnapshot is the part of an Agent's configuration a Run must not
// change.
type agentSnapshot struct {
	id       runinfo.AgentID
	model    string
	handoffs int
}

func snapshot(a *agent.Agent) agentSnapshot {
	return agentSnapshot{a.ID(), a.Model(), len(a.Handoffs())}
}
