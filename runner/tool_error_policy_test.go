package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// policyMatrix is every combination of the Execution and LimitExceeded
// actions, the classes a nested failure can land in.
var policyMatrix = map[string]ToolErrorPolicy{
	"exec-abort/limit-abort":   {},
	"exec-abort/limit-result":  {LimitExceeded: ReturnErrorToModel},
	"exec-result/limit-abort":  {Execution: ReturnErrorToModel},
	"exec-result/limit-result": {Execution: ReturnErrorToModel, LimitExceeded: ReturnErrorToModel},
}

// latestToolResult returns the last tool result in the latest request made to
// the model modelName.
func latestToolResult(t *testing.T, fake *faketest.Provider, modelName string) items.FunctionResult {
	t.Helper()
	reqs := requestsFor(fake, modelName)
	if len(reqs) == 0 {
		t.Fatalf("no request to %q", modelName)
	}
	var out *items.FunctionResult
	for _, it := range reqs[len(reqs)-1].Items {
		if it.Kind == items.ItemToolResult {
			out = it.ToolResult
		}
	}
	if out == nil {
		t.Fatalf("no tool result in the last request to %q", modelName)
	}
	return *out
}

// A function tool handler that returns an error matching
// ErrAgentToolMaxTurnsExceeded, here one it got from an independent Runner,
// is an Execution failure: the class follows where the failure came from,
// not what it matches.
func TestFunctionToolTurnLimitErrorIsExecution(t *testing.T) {
	inner := func() error {
		child := mustAgent(t, "IC", agent.WithModel("ic"), agent.WithTools(countingTool(t, "ic_tool", new(atomic.Int32))))
		at := mustAgentTool(t, child, agent.WithAgentToolName("ask_ic"), agent.WithAgentToolMaxTurns(1))
		root := mustAgent(t, "IR", agent.WithModel("ir"), agent.WithAgentTools(at))
		fake := routedProvider(map[string][]faketest.Response{
			"ir": {calls(atcall("1", "ask_ic", "x")), text("never")},
			"ic": {calls(hcall("c1", "ic_tool")), text("never")},
		})
		// The inner Runner aborts on its AgentTool's own limit.
		_, err := runWith(t, fake, root, "hi", WithToolErrorPolicy(ToolErrorPolicy{}))
		return err
	}
	innerErr := inner()
	if !errors.Is(innerErr, ErrAgentToolMaxTurnsExceeded) {
		t.Fatalf("inner Runner: err = %v", innerErr)
	}
	for name, herr := range map[string]error{
		"sentinel":             fmt.Errorf("wrapped: %w", ErrAgentToolMaxTurnsExceeded),
		"other Runner's error": innerErr,
	} {
		fn, err := tool.FunctionOf("relay", "d", json.RawMessage(`{"type":"object"}`),
			func(context.Context, map[string]any) (string, error) { return "", herr })
		if err != nil {
			t.Fatal(err)
		}
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fn))

		// The default returns limits to the model but aborts on Execution.
		fake := faketest.New(calls(hcall("c1", "relay")), text("never"))
		if _, err := runWith(t, fake, a, "hi"); !errors.Is(err, tool.ErrExecution) || fake.Calls() != 1 {
			t.Errorf("%s/default: err = %v, calls = %d", name, err, fake.Calls())
		}

		// Execution answered, limits aborting: the call is answered as an
		// ordinary execution failure.
		fake = faketest.New(calls(hcall("c1", "relay")), text("ok"))
		res, err := runWith(t, fake, a, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
		if err != nil || res.FinalOutput != "ok" {
			t.Fatalf("%s/exec-result: res = %+v, err = %v", name, res, err)
		}
		if r := lastResults(fake)["c1"]; !r.IsError || r.Output != toolErrorOutput {
			t.Errorf("%s/exec-result: result = %+v", name, r)
		}
	}
}

// An AgentTool whose nested execution exhausts its own turn limit is in the
// LimitExceeded class, whatever the Execution action.
func TestAgentToolOwnTurnLimitMatrix(t *testing.T) {
	for name, p := range policyMatrix {
		child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(countingTool(t, "c_tool", new(atomic.Int32))))
		at := mustAgentTool(t, child, agent.WithAgentToolName("ask_c"), agent.WithAgentToolMaxTurns(1))
		parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(at))
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("parent done")},
			"c": {calls(hcall("c1", "c_tool")), text("never")},
		})
		res, err := runWith(t, fake, parent, "hi", WithToolErrorPolicy(p))
		if p.LimitExceeded == AbortExecution {
			if res != nil || !errors.Is(err, ErrAgentToolMaxTurnsExceeded) || !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, tool.ErrExecution) {
				t.Errorf("%s: err = %v", name, err)
			}
			continue
		}
		if err != nil || res.FinalOutput != "parent done" {
			t.Fatalf("%s: res = %+v, err = %v", name, res, err)
		}
		if r := latestToolResult(t, fake, "p"); !r.IsError || r.Output != agentToolLimitOutput || r.CallID != "1" {
			t.Errorf("%s: result = %+v", name, r)
		}
	}
}

// A function tool timeout inside an AgentTool is decided by the nested
// execution's LimitExceeded action. When that aborts the nested execution,
// the parent sees an AgentTool failure and applies its Execution action.
func TestNestedToolTimeoutMatrix(t *testing.T) {
	for name, p := range policyMatrix {
		slow := sleepyTool(t, "slow", time.Second, true, tool.WithTimeout(10*time.Millisecond))
		child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(slow))
		parent := mustAgent(t, "P", agent.WithModel("p"),
			agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("parent done")},
			"c": {calls(hcall("c1", "slow")), text("child done")},
		})
		res, err := runWith(t, fake, parent, "hi", WithToolErrorPolicy(p))
		switch {
		case p.LimitExceeded == ReturnErrorToModel:
			// The child gets the timeout result and finishes normally.
			if err != nil || res.FinalOutput != "parent done" {
				t.Fatalf("%s: res = %+v, err = %v", name, res, err)
			}
			if r := latestToolResult(t, fake, "c"); !r.IsError || r.Output != tool.TimeoutOutput {
				t.Errorf("%s: child result = %+v", name, r)
			}
			if r := latestToolResult(t, fake, "p"); r.IsError || r.Output != `"child done"` {
				t.Errorf("%s: parent result = %+v", name, r)
			}
		case p.Execution == ReturnErrorToModel:
			// The child aborts; the parent answers the AgentTool failure as
			// an execution failure, not as a timeout.
			if err != nil || res.FinalOutput != "parent done" {
				t.Fatalf("%s: res = %+v, err = %v", name, res, err)
			}
			if r := latestToolResult(t, fake, "p"); !r.IsError || r.Output != toolErrorOutput {
				t.Errorf("%s: parent result = %+v", name, r)
			}
		default:
			var te *tool.TimeoutError
			if res != nil || !errors.As(err, &te) || te.Tool != "slow" || !errors.Is(err, ErrAgentToolFailed) {
				t.Errorf("%s: err = %v", name, err)
			}
		}
	}
}

// Three levels: P calls C, which calls G, whose own turn limit is
// exhausted. G's limit is C's call's LimitExceeded; if it aborts C, the
// failure reaching P is an ordinary AgentTool failure under P's Execution.
func TestThreeLevelTurnLimitPolicy(t *testing.T) {
	for name, p := range policyMatrix {
		g := mustAgent(t, "G", agent.WithModel("g"), agent.WithTools(countingTool(t, "g_tool", new(atomic.Int32))))
		c := mustAgent(t, "C", agent.WithModel("c"),
			agent.WithAgentTools(mustAgentTool(t, g, agent.WithAgentToolName("ask_g"), agent.WithAgentToolMaxTurns(1))))
		parent := mustAgent(t, "P", agent.WithModel("p"),
			agent.WithAgentTools(mustAgentTool(t, c, agent.WithAgentToolName("ask_c"))))
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("p1", "ask_c", "x")), text("parent done")},
			"c": {calls(atcall("c1", "ask_g", "y")), text("child done")},
			"g": {calls(hcall("g1", "g_tool")), text("never")},
		})
		res, err := runWith(t, fake, parent, "hi", WithToolErrorPolicy(p))
		switch {
		case p.LimitExceeded == ReturnErrorToModel:
			if err != nil || res.FinalOutput != "parent done" {
				t.Fatalf("%s: res = %+v, err = %v", name, res, err)
			}
			if r := latestToolResult(t, fake, "c"); !r.IsError || r.Output != agentToolLimitOutput || r.CallID != "c1" {
				t.Errorf("%s: C's result = %+v", name, r)
			}
			if r := latestToolResult(t, fake, "p"); r.IsError || r.Output != `"child done"` {
				t.Errorf("%s: P's result = %+v", name, r)
			}
		case p.Execution == ReturnErrorToModel:
			// C aborts on G's limit; for P that is not its call's own limit.
			if err != nil || res.FinalOutput != "parent done" {
				t.Fatalf("%s: res = %+v, err = %v", name, res, err)
			}
			if r := latestToolResult(t, fake, "p"); !r.IsError || r.Output != toolErrorOutput || r.CallID != "p1" {
				t.Errorf("%s: P's result = %+v", name, r)
			}
		default:
			if res != nil || !errors.Is(err, ErrAgentToolMaxTurnsExceeded) || !errors.Is(err, ErrAgentToolFailed) {
				t.Errorf("%s: err = %v", name, err)
			}
		}
	}
}
