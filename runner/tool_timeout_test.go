package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// sleepyTool returns a tool whose handler waits d, honoring its context
// when aware is set, and then returns "done".
func sleepyTool(t *testing.T, name string, d time.Duration, aware bool, opts ...tool.Option) *tool.Function {
	t.Helper()
	h := func(ctx context.Context, _ map[string]any) (string, error) {
		if !aware {
			time.Sleep(d)
			return "done", nil
		}
		select {
		case <-time.After(d):
			return "done", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`), h, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

// lastResults returns the tool results of the last recorded request.
func lastResults(fake *faketest.Provider) map[string]items.FunctionResult {
	reqs := fake.Requests()
	out := map[string]items.FunctionResult{}
	for _, it := range reqs[len(reqs)-1].Items {
		if it.Kind == items.ItemToolResult {
			out[it.ToolResult.CallID] = *it.ToolResult
		}
	}
	return out
}

func TestToolTimeoutConfiguration(t *testing.T) {
	cases := map[string][]tool.Option{
		"zero":     {tool.WithTimeout(0)},
		"negative": {tool.WithTimeout(-time.Second)},
	}
	for name, opts := range cases {
		if _, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler, opts...); !errors.Is(err, tool.ErrInvalidTool) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	fnTool, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler,
		tool.WithTimeout(time.Second))
	if err != nil || fnTool.Timeout() != time.Second {
		t.Fatalf("tool = %+v, err = %v", fnTool, err)
	}
}

func TestToolTimeoutErrorContract(t *testing.T) {
	var err error = &tool.TimeoutError{Tool: "slow", CallID: "c1", Timeout: 50 * time.Millisecond}
	if !errors.Is(err, tool.ErrTimeout) || !errors.Is(err, tool.ErrExecution) {
		t.Fatalf("err = %v", err)
	}
	if msg := err.Error(); !strings.Contains(msg, `"slow"`) || !strings.Contains(msg, "50ms") || !strings.HasPrefix(msg, "agents: ") {
		t.Fatalf("message = %q", msg)
	}
}

func TestToolTimeoutAsResult(t *testing.T) {
	for name, aware := range map[string]bool{"context-aware": true, "context-blind": false} {
		for pname, policy := range policies {
			fnTool := sleepyTool(t, "slow", 200*time.Millisecond, aware, tool.WithTimeout(20*time.Millisecond))
			a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
			fake := faketest.New(calls(hcall("c1", "slow")), text("ok"))
			start := time.Now()
			// The LimitExceeded action applies whatever the Execution action is.
			res, err := runWith(t, fake, a, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy, LimitExceeded: ReturnErrorToModel}))
			if err != nil || res.FinalOutput != "ok" {
				t.Fatalf("%s/%s: res = %+v, err = %v", name, pname, res, err)
			}
			if aware && time.Since(start) > 150*time.Millisecond {
				t.Errorf("%s/%s: the handler did not observe the deadline", name, pname)
			}
			r := lastResults(fake)["c1"]
			if !r.IsError || r.Output != tool.TimeoutOutput {
				t.Errorf("%s/%s: result = %+v", name, pname, r)
			}
		}
	}
}

func TestToolTimeoutFails(t *testing.T) {
	fnTool := sleepyTool(t, "slow", time.Second, true,
		tool.WithTimeout(20*time.Millisecond))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(calls(hcall("c1", "slow")), text("never"))
	// LimitExceeded: AbortExecution (the default) applies whatever the Execution action is.
	_, err := runWith(t, fake, a, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	var te *tool.TimeoutError
	if !errors.As(err, &te) || te.Tool != "slow" || te.CallID != "c1" || te.Timeout != 20*time.Millisecond ||
		!errors.Is(err, tool.ErrExecution) || fake.Calls() != 1 {
		t.Fatalf("err = %v, calls = %d", err, fake.Calls())
	}
}

func TestToolTimeoutFastHandlerUnaffected(t *testing.T) {
	fnTool := sleepyTool(t, "fast", 0, true, tool.WithTimeout(time.Second))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(calls(hcall("c1", "fast")), text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if r := lastResults(fake)["c1"]; r.IsError || r.Output != `"done"` {
		t.Fatalf("result = %+v", r)
	}
}

func TestToolTimeoutRunCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	h := func(hctx context.Context, _ map[string]any) (string, error) {
		cancel()
		<-hctx.Done()
		time.Sleep(30 * time.Millisecond) // past the tool deadline too
		return "", hctx.Err()
	}
	fnTool, err := tool.FunctionOf("slow", "d", json.RawMessage(`{"type":"object"}`), h, tool.WithTimeout(10*time.Millisecond))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(calls(hcall("c1", "slow")), text("never"))
	_, err = mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, tool.ErrTimeout) {
		t.Fatalf("err = %v", err)
	}
}

func TestToolTimeoutGuardrailsAndHooks(t *testing.T) {
	var guarded atomic.Int32
	g, err := tool.NewOutputGuardrail("g", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		guarded.Add(1)
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fnTool := sleepyTool(t, "slow", time.Second, true, tool.WithTimeout(10*time.Millisecond), tool.WithOutputGuardrails(g))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	var ended items.FunctionResult
	hooks := hooks.Hooks{OnToolEnd: func(_ context.Context, info hooks.ToolEndInfo) error { ended = info.Result; return nil }}
	fake := faketest.New(calls(hcall("c1", "slow")), text("ok"))
	if _, err := runWith(t, fake, a, "hi", WithRunHooks(hooks)); err != nil {
		t.Fatal(err)
	}
	if guarded.Load() != 0 || !ended.IsError || ended.Output != tool.TimeoutOutput {
		t.Fatalf("guardrail calls = %d, end hook result = %+v", guarded.Load(), ended)
	}
}

func TestToolTimeoutConcurrentBatch(t *testing.T) {
	slow := sleepyTool(t, "slow", time.Second, true, tool.WithTimeout(20*time.Millisecond))
	other := sleepyTool(t, "other", 60*time.Millisecond, true)
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(slow, other))
	fake := faketest.New(calls(hcall("c1", "slow"), hcall("c2", "other")), text("ok"))
	if _, err := runWith(t, fake, a, "hi", WithToolConcurrency(2)); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	var ids []string
	for _, it := range reqs[1].Items {
		if it.Kind == items.ItemToolResult {
			ids = append(ids, it.ToolResult.CallID)
		}
	}
	rs := lastResults(fake)
	if strings.Join(ids, ",") != "c1,c2" || !rs["c1"].IsError || rs["c2"].IsError || rs["c2"].Output != `"done"` {
		t.Fatalf("ids = %v, results = %+v", ids, rs)
	}
}
