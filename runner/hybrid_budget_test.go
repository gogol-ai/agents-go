package runner

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func TestHybridBudgetProviderBoundary(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	for _, tc := range []struct {
		name     string
		response faketest.Response
		want     error
	}{
		{"provider error", faketest.Response{Err: faketest.ErrExhausted}, faketest.ErrExhausted},
		{"invalid response", resp(model.Response{}), model.ErrInvalidResponse},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fake := faketest.New(tc.response)
			r := mustRunner(t, WithProvider(fake), WithMaxTurns(1))
			s := r.newRootState(a, "input")
			if _, err := r.run(context.Background(), s); !errors.Is(err, tc.want) {
				t.Fatalf("error = %v", err)
			}
			if fake.Calls() != 1 || s.turn != 1 || s.budget.turns != 1 {
				t.Fatalf("calls=%d local=%d total=%d", fake.Calls(), s.turn, s.budget.turns)
			}
			if _, err := r.runSingleTurn(context.Background(), s); !errors.Is(err, ErrTotalTurnsExceeded) || fake.Calls() != 1 {
				t.Fatalf("second admission: %v, calls=%d", err, fake.Calls())
			}
		})
	}
}

func TestHybridBudgetPreProviderFailureDoesNotCharge(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	fake := faketest.New(resp(faketest.TextResponse("unused")))
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(1))
	s := r.newRootState(a, "input")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := r.runSingleTurn(ctx, s); !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v", err)
	}
	if fake.Calls() != 0 || s.turn != 0 || s.budget.turns != 0 {
		t.Fatalf("charged before provider: calls=%d local=%d total=%d", fake.Calls(), s.turn, s.budget.turns)
	}
	// An invalid execution state fails request preparation before admission.
	s.current = nil
	if _, err := r.runSingleTurn(context.Background(), s); !errors.Is(err, ErrInvalidStep) {
		t.Fatalf("preparation error = %v", err)
	}
	if fake.Calls() != 0 || s.turn != 0 || s.budget.turns != 0 {
		t.Fatalf("preparation charged a turn")
	}
}

func TestHybridBudgetTotalPrecedesChildLocal(t *testing.T) {
	b := &executionBudget{maxTotalTurns: 1, turns: 1}
	child := &runState{budget: b, depth: 1, maxTurns: 1, turn: 1}
	if err := b.admitModelTurn(child); !errors.Is(err, ErrTotalTurnsExceeded) || !errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrAgentToolMaxTurnsExceeded) {
		t.Fatalf("precedence: %v", err)
	}
	b.maxTotalTurns = 2
	if err := b.admitModelTurn(child); !errors.Is(err, ErrAgentToolMaxTurnsExceeded) || !errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("local identity: %v", err)
	}
}

func TestHybridBudgetAgentToolRunsOnParentFinalLocalTurn(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "task")), text("unused")},
		"c": {text("child answer")},
	})
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(1), WithMaxTotalTurns(3))
	s := r.newRootState(f.p, "input")
	if _, err := r.run(context.Background(), s); !errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrTotalTurnsExceeded) {
		t.Fatalf("parent local limit: %v", err)
	}
	if len(requestsFor(fake, "c")) != 1 || fake.Calls() != 2 || s.turn != 1 || s.budget.turns != 2 {
		t.Fatalf("child did not run: calls=%d root=%d total=%d", fake.Calls(), s.turn, s.budget.turns)
	}
	if len(s.items) != 3 || s.items[2].Kind != items.ItemToolResult || s.items[2].ToolResult.CallID != "1" {
		t.Fatalf("tool result not recorded: %+v", s.items)
	}
}

func TestHybridBudgetResultCounters(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "task")), text("root answer")},
		"c": {calls(hcall("c1", "c_tool")), calls(hcall("c2", "c_tool")), text("child answer")},
	})
	res, err := runWith(t, fake, f.p, "input", WithMaxTurns(2), WithMaxTotalTurns(5))
	if err != nil || res.Turns != 5 || res.RootTurns != 2 || res.FinalOutput != "root answer" || res.LastAgent != f.p || res.AgentID != f.p.ID() {
		t.Fatalf("result: %+v, %v", res, err)
	}
	if !(0 <= res.RootTurns && res.RootTurns <= res.Turns && res.Turns <= 5) {
		t.Fatalf("invariant: %+v", res)
	}
}

func TestHybridBudgetChildLocalFailurePolicies(t *testing.T) {
	for _, tc := range []struct {
		name  string
		opts  []Option
		abort bool
	}{
		{"default result", nil, false},
		{"explicit abort", []Option{WithToolErrorPolicy(ToolErrorPolicy{})}, true},
		{"explicit result", []Option{WithToolErrorPolicy(ToolErrorPolicy{LimitExceeded: ReturnErrorToModel})}, false},
		{"execution result does not cover it", []Option{WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var toolRuns int
			child := mustAgent(t, "Child", agent.WithModel("c"), agent.WithInstructions("SECRET-INSTRUCTIONS"), agent.WithTools(weatherTool(t, &toolRuns)))
			at := mustAgentTool(t, child, agent.WithAgentToolName("ask_child"), agent.WithAgentToolMaxTurns(1))
			parent := mustAgent(t, "Parent", agent.WithModel("p"), agent.WithAgentTools(at))
			fake := routedProvider(map[string][]faketest.Response{
				"p": {calls(atcall("1", "ask_child", "SECRET-INPUT")), text("done")},
				"c": {calls(call("c1", "get_weather", `{"city":"x"}`))},
			})
			opts := append([]Option{WithMaxTurns(2), WithMaxTotalTurns(5)}, tc.opts...)
			res, err := runWith(t, fake, parent, "root", opts...)
			if tc.abort {
				if res != nil || !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, ErrAgentToolMaxTurnsExceeded) || !errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrTotalTurnsExceeded) {
					t.Fatalf("abort error: %v", err)
				}
				if strings.Contains(err.Error(), "SECRET-") {
					t.Fatalf("sensitive content in error: %v", err)
				}
				return
			}
			if err != nil || res.Turns != 3 || res.RootTurns != 2 || toolRuns != 1 {
				t.Fatalf("result: %+v, err=%v, tool runs=%d", res, err, toolRuns)
			}
			req := requestsFor(fake, "p")[1]
			if len(req.Items) != 3 || req.Items[2].ToolResult.CallID != "1" || !req.Items[2].ToolResult.IsError || req.Items[2].ToolResult.Output != agentToolLimitOutput {
				t.Fatalf("safe result: %+v", req.Items)
			}
		})
	}
}

func TestHybridBudgetCancellationPrecedesTotal(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	fake := faketest.New(resp(faketest.TextResponse("unused")))
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(1))
	s := r.newRootState(a, "input")
	s.budget.turns = 1
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := r.run(ctx, s); !errors.Is(err, context.Canceled) || errors.Is(err, ErrTotalTurnsExceeded) || fake.Calls() != 0 {
		t.Fatalf("priority: %v, calls=%d", err, fake.Calls())
	}
}

func TestHybridBudgetCancellationPrecedesProviderError(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	providerErr := errors.New("provider failed")
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		cancel()
		return model.Response{}, providerErr
	})
	r := mustRunner(t, WithProvider(fake))
	a := mustAgent(t, "A", agent.WithModel("m"))
	s := r.newRootState(a, "input")
	if _, err := r.run(ctx, s); !errors.Is(err, context.Canceled) || errors.Is(err, providerErr) {
		t.Fatalf("cancellation must take priority: %v", err)
	}
	if fake.Calls() != 1 || s.turn != 1 || s.budget.turns != 1 {
		t.Fatalf("started turn not charged: calls=%d local=%d total=%d", fake.Calls(), s.turn, s.budget.turns)
	}
}

func TestHybridBudgetFreshLimitOnRepeatedCalls(t *testing.T) {
	child := mustAgent(t, "Child", agent.WithModel("c"))
	parent := mustAgent(t, "Parent", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_child"), agent.WithAgentToolMaxTurns(1))))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_child", "first")), calls(atcall("2", "ask_child", "second")), text("done")},
		"c": {text("one"), text("two")},
	})
	res, err := runWith(t, fake, parent, "input", WithMaxTurns(3), WithMaxTotalTurns(5))
	if err != nil || res.Turns != 5 || res.RootTurns != 3 || len(requestsFor(fake, "c")) != 2 {
		t.Fatalf("result: %+v, err=%v", res, err)
	}
}

func TestHybridBudgetChildHandoffKeepsLocalCounter(t *testing.T) {
	dest := mustAgent(t, "Dest", agent.WithModel("d"))
	child := mustAgent(t, "Child", agent.WithModel("c"), agent.WithHandoffs(agent.HandoffTo(dest)))
	parent := mustAgent(t, "Parent", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_child"), agent.WithAgentToolMaxTurns(1))))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_child", "task")), text("done")},
		"c": {calls(hcall("h1", "transfer_to_dest"))},
		"d": {text("must not run")},
	})
	res, err := runWith(t, fake, parent, "input", WithMaxTurns(2), WithMaxTotalTurns(4))
	if err != nil || res.Turns != 3 || res.RootTurns != 2 || len(requestsFor(fake, "d")) != 0 {
		t.Fatalf("result: %+v, err=%v", res, err)
	}
	req := requestsFor(fake, "p")[1]
	if !req.Items[2].ToolResult.IsError || req.Items[2].ToolResult.CallID != "1" {
		t.Fatalf("result: %+v", req.Items[2])
	}
}

func TestHybridBudgetDefaultChildLimitTen(t *testing.T) {
	f := newFamily(t)
	childResponses := make([]faketest.Response, 10)
	for i := range childResponses {
		childResponses[i] = calls(hcall(fmt.Sprintf("c%d", i), "c_tool"))
	}
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "task")), text("done")},
		"c": childResponses,
	})
	res, err := runWith(t, fake, f.p, "input", WithMaxTurns(2), WithMaxTotalTurns(20))
	if err != nil || res.Turns != 12 || res.RootTurns != 2 || len(requestsFor(fake, "c")) != 10 || f.cTool.Load() != 10 {
		t.Fatalf("default child limit: %+v, err=%v, calls=%d", res, err, fake.Calls())
	}
}

// TestAgentToolTurnLimits checks the local turn limit of a nested
// execution: DefaultMaxTurns unless WithAgentToolMaxTurns sets one, whatever
// the Runner's own WithMaxTurns says.
func TestAgentToolTurnLimits(t *testing.T) {
	loop := mustTool(t, "loop")
	for _, tc := range []struct {
		name   string
		opts   []agent.AgentToolOption
		runner []Option
		want   int
	}{
		{"default", nil, nil, DefaultMaxTurns},
		{"explicit", []agent.AgentToolOption{agent.WithAgentToolMaxTurns(5)}, nil, 5},
		{"runner max turns", nil, []Option{WithMaxTurns(20)}, DefaultMaxTurns},
	} {
		t.Run(tc.name, func(t *testing.T) {
			child := mustAgent(t, "Child", agent.WithModel("c"), agent.WithTools(loop))
			opts := append([]agent.AgentToolOption{agent.WithAgentToolName("ask_child")}, tc.opts...)
			parent := mustAgent(t, "Parent", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, opts...)))
			childCalls, parentCalls := 0, 0
			fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
				if req.Model == "c" {
					childCalls++
					return faketest.CallsResponse(fc(fmt.Sprintf("l%d", childCalls), "loop", `{}`)), nil
				}
				parentCalls++
				if parentCalls > 1 {
					return faketest.TextResponse("done"), nil
				}
				return faketest.CallsResponse(atcall("a1", "ask_child", "go")), nil
			})
			r := mustRunner(t, append([]Option{WithProvider(fake), WithMaxTotalTurns(100), WithMaxToolCalls(100)}, tc.runner...)...)
			// The local limit fails the nested execution only; under the
			// default failure policy the parent gets an error result.
			res, err := r.Run(context.Background(), parent, items.UserMessage("input"))
			if err != nil || res.FinalOutput != "done" || childCalls != tc.want {
				t.Fatalf("err = %v, child turns = %d, want %d", err, childCalls, tc.want)
			}
		})
	}
	for _, n := range []int{0, -1} {
		if _, err := agent.NewAgentTool(mustAgent(t, "X", agent.WithModel("m")), agent.WithAgentToolMaxTurns(n)); !errors.Is(err, agent.ErrInvalidAgentTool) {
			t.Errorf("max turns %d: err = %v", n, err)
		}
	}
}
