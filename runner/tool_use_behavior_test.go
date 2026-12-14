package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// valTool returns a function tool whose handler returns v.
func valTool[Out any](t *testing.T, name string, v Out) *tool.Function {
	t.Helper()
	return concTool(t, name, func(context.Context) (Out, error) { return v, nil })
}

// ranTool returns a function tool that answers out and counts its runs.
func ranTool(t *testing.T, name, out string, n *int) *tool.Function {
	t.Helper()
	return concTool(t, name, func(context.Context) (string, error) {
		*n++
		return out, nil
	})
}

// --- 1.1 type ---

func TestToolUseBehaviorZeroValueIsRunLLMAgain(t *testing.T) {
	if !reflect.DeepEqual(agent.ToolUseBehavior{}, agent.RunLLMAgain()) {
		t.Fatal("zero value differs from RunLLMAgain")
	}
	for name, b := range map[string]agent.ToolUseBehavior{"zero": {}, "run_llm_again": agent.RunLLMAgain()} {
		t.Run(name, func(t *testing.T) {
			fake := faketest.New(calls(call("1", "x", `{}`)), text("done"))
			a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "x", "X")), agent.WithToolUseBehavior(b))
			res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
			if err != nil || res.FinalOutput != "done" || fake.Calls() != 2 {
				t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
			}
		})
	}
}

func TestStopAtToolsCopiesNames(t *testing.T) {
	names := []string{"x"}
	b := agent.StopAtTools(names...)
	names[0] = "y"
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "x", "X")), agent.WithToolUseBehavior(b))
	fake := faketest.New(calls(call("1", "x", `{}`)))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "X" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

// --- 1.2 configuration ---

func TestWithToolUseBehaviorValidation(t *testing.T) {
	keep := func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
		return agent.ToolUseDecision{}, nil
	}
	b := mustAgent(t, "B", agent.WithModel("m"))
	at := mustAgentTool(t, b, agent.WithAgentToolName("ask_b"))
	ops := []agent.Option{agent.WithModel("m"), agent.WithTools(valTool(t, "x", "X")), agent.WithAgentTools(at), agent.WithHandoffs(agent.HandoffTo(b))}
	cases := []struct {
		name string
		opts []agent.Option
		ok   bool
	}{
		{"run again", []agent.Option{agent.WithToolUseBehavior(agent.RunLLMAgain())}, true},
		{"stop on first", []agent.Option{agent.WithToolUseBehavior(agent.StopOnFirstTool())}, true},
		{"stop at function tool", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools("x"))}, true},
		{"stop at agent tool", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools("ask_b", "x"))}, true},
		{"custom", []agent.Option{agent.WithToolUseBehavior(agent.ToolsToFinalOutput(keep))}, true},
		{"twice", []agent.Option{agent.WithToolUseBehavior(agent.StopOnFirstTool()), agent.WithToolUseBehavior(agent.RunLLMAgain())}, false},
		{"no names", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools())}, false},
		{"empty name", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools("x", ""))}, false},
		{"repeated name", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools("x", "x"))}, false},
		{"unknown name", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools("lookup"))}, false},
		{"handoff name", []agent.Option{agent.WithToolUseBehavior(agent.StopAtTools("transfer_to_b"))}, false},
		{"nil function", []agent.Option{agent.WithToolUseBehavior(agent.ToolsToFinalOutput(nil))}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := agent.New("A", append(slices.Clone(ops), c.opts...)...)
			if c.ok && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !c.ok && !errors.Is(err, agent.ErrInvalid) {
				t.Fatalf("err = %v, want agent.ErrInvalid", err)
			}
		})
	}
}

func TestToolUseBehaviorWithoutTools(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(text("hello"))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "hello" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

// --- 1.3 errors ---

var errBehaviorTest = errors.New("behavior broke")

func TestToolUseBehaviorErrorContract(t *testing.T) {
	e := &agent.ToolUseBehaviorError{AgentID: "a1", Err: errBehaviorTest}
	if !errors.Is(e, agent.ErrToolUseBehavior) || !errors.Is(e, errBehaviorTest) {
		t.Fatalf("error does not match its sentinels: %v", e)
	}
	var te *agent.ToolUseBehaviorError
	if !errors.As(fmt.Errorf("wrapped: %w", e), &te) || te.AgentID != "a1" {
		t.Fatal("errors.As does not extract fields")
	}
	for _, s := range []error{tool.ErrExecution, hooks.ErrFailed, model.ErrInvalidResponse, guardrail.ErrFailed} {
		if errors.Is(e, s) {
			t.Fatalf("tool use behavior error matches %v", s)
		}
	}
	p := &agent.ToolUseBehaviorError{AgentID: "a1"}
	if !errors.Is(p, agent.ErrToolUseBehavior) || !strings.Contains(p.Error(), "panicked") {
		t.Fatalf("panic error: %v", p)
	}
}

// --- 2.1 decision ---

func decide(t *testing.T, a *agent.Agent, rs ...agent.ToolCallResult) (string, bool) {
	t.Helper()
	out, ok, err := (&runState{current: a}).decideToolUse(context.Background(), rs)
	if err != nil {
		t.Fatal(err)
	}
	return out, ok
}

func result(id, name, output string, isErr bool) agent.ToolCallResult {
	return agent.ToolCallResult{
		Call:     call(id, name, `{}`),
		Result:   items.FunctionResult{CallID: id, Output: output, IsError: isErr},
		ToolType: tool.TypeFunction,
	}
}

func TestToolUseDecision(t *testing.T) {
	tools := agent.WithTools(valTool(t, "x", 1), valTool(t, "y", 1))
	first := mustAgent(t, "A", agent.WithModel("m"), tools, agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	atY := mustAgent(t, "A", agent.WithModel("m"), tools, agent.WithToolUseBehavior(agent.StopAtTools("y")))
	again := mustAgent(t, "A", agent.WithModel("m"), tools)
	type obj struct {
		A int `json:"a"`
	}
	ot, err := output.TypeOf[obj](json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}`))
	if err != nil {
		t.Fatal(err)
	}
	structured := mustAgent(t, "S", agent.WithModel("m"), tools, agent.WithOutputType(ot), agent.WithToolUseBehavior(agent.StopOnFirstTool()))

	cases := []struct {
		name  string
		agent *agent.Agent
		rs    []agent.ToolCallResult
		want  string
		final bool
	}{
		{"string unquoted", first, []agent.ToolCallResult{result("1", "x", `"Sunny"`, false)}, "Sunny", true},
		{"number as json", first, []agent.ToolCallResult{result("1", "x", `21`, false)}, "21", true},
		{"object as json", first, []agent.ToolCallResult{result("1", "x", `{"temp":21}`, false)}, `{"temp":21}`, true},
		{"null stays json", first, []agent.ToolCallResult{result("1", "x", `null`, false)}, "null", true},
		{"agent tool string", first, []agent.ToolCallResult{{Call: call("1", "ask", `{}`), Result: items.FunctionResult{CallID: "1", Output: `"All clear"`}, ToolType: tool.TypeAgent}}, "All clear", true},
		{"first in call order", first, []agent.ToolCallResult{result("1", "x", `"a"`, false), result("2", "y", `"b"`, false)}, "a", true},
		{"error skipped", first, []agent.ToolCallResult{result("1", "x", `{"error":"e"}`, true), result("2", "y", `"b"`, false)}, "b", true},
		{"only errors", first, []agent.ToolCallResult{result("1", "x", `{"error":"e"}`, true)}, "", false},
		{"named second", atY, []agent.ToolCallResult{result("1", "x", `"a"`, false), result("2", "y", `"b"`, false)}, "b", true},
		{"named absent", atY, []agent.ToolCallResult{result("1", "x", `"a"`, false)}, "", false},
		{"named error", atY, []agent.ToolCallResult{result("1", "y", `{"error":"e"}`, true)}, "", false},
		{"run again", again, []agent.ToolCallResult{result("1", "x", `"a"`, false)}, "", false},
		{"structured keeps string json", structured, []agent.ToolCallResult{result("1", "x", `"a"`, false)}, `"a"`, true},
		{"structured keeps object", structured, []agent.ToolCallResult{result("1", "x", `{ "a": 1 }`, false)}, `{ "a": 1 }`, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out, final := decide(t, c.agent, c.rs...)
			if out != c.want || final != c.final {
				t.Fatalf("got (%q, %v), want (%q, %v)", out, final, c.want, c.final)
			}
		})
	}
}

// --- 2.2 custom function ---

func TestToolsToFinalOutputInput(t *testing.T) {
	var seen agent.ToolResultsInput
	fn := func(_ context.Context, in agent.ToolResultsInput) (agent.ToolUseDecision, error) {
		seen = in
		// Mutating the input must not reach history.
		in.Results[0].Call.Arguments[0] = 'X'
		in.Results[0].Result.Output = "mutated"
		in.Results[1].Call.Name = "mutated"
		return agent.ToolUseDecision{Final: true, Output: "done"}, nil
	}
	x := strTool(t, "x", "", errors.New("boom"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(x, valTool(t, "y", "Y")), agent.WithToolUseBehavior(agent.ToolsToFinalOutput(fn)))
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)), text("again"))
	r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	s := session.NewMemory()
	res, err := runSession(t, r, s, a, "hi")
	if err != nil || res.FinalOutput != "done" || fake.Calls() != 1 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
	if seen.Agent != a.Info() || len(seen.Results) != 2 || !seen.Results[0].Result.IsError || seen.Results[1].Result.IsError ||
		seen.Results[1].ToolType != tool.TypeFunction {
		t.Fatalf("input = %+v", seen)
	}
	h := loadAll(t, s)
	if got := kinds(h.Items); got != "u:hi c:1 c:2 r:1 r:2 a:done" {
		t.Fatalf("history = %s", got)
	}
	if string(h.Items[1].ToolCall.Arguments) != `{}` || h.Items[2].ToolCall.Name != "y" || h.Items[3].ToolResult.Output == "mutated" {
		t.Fatalf("history changed by the function: %+v", h.Items)
	}
}

func TestToolsToFinalOutputContinues(t *testing.T) {
	fn := func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
		return agent.ToolUseDecision{Output: "ignored"}, nil
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "x", "X")), agent.WithToolUseBehavior(agent.ToolsToFinalOutput(fn)))
	fake := faketest.New(calls(call("1", "x", `{}`)), text("done"))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "done" || fake.Calls() != 2 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
}

func TestToolsToFinalOutputFailures(t *testing.T) {
	var cancel context.CancelFunc
	cases := map[string]struct {
		fn    func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error)
		check func(t *testing.T, err error)
	}{
		"error": {
			fn: func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
				return agent.ToolUseDecision{Final: true, Output: "x"}, errBehaviorTest
			},
			check: func(t *testing.T, err error) {
				var te *agent.ToolUseBehaviorError
				if !errors.As(err, &te) || te.AgentID != "a1" || !errors.Is(err, errBehaviorTest) {
					t.Fatalf("err = %v", err)
				}
			},
		},
		"panic": {
			fn: func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) { panic("secret") },
			check: func(t *testing.T, err error) {
				if !errors.Is(err, agent.ErrToolUseBehavior) || strings.Contains(err.Error(), "secret") {
					t.Fatalf("err = %v", err)
				}
			},
		},
		"cancelled": {
			fn: func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
				cancel()
				return agent.ToolUseDecision{}, errBehaviorTest
			},
			check: func(t *testing.T, err error) {
				if !errors.Is(err, context.Canceled) || errors.Is(err, agent.ErrToolUseBehavior) {
					t.Fatalf("err = %v", err)
				}
			},
		},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			var ctx context.Context
			ctx, cancel = context.WithCancel(context.Background())
			defer cancel()
			a := mustAgent(t, "A", agent.WithID("a1"), agent.WithModel("m"), agent.WithTools(valTool(t, "x", "X")),
				agent.WithToolUseBehavior(agent.ToolsToFinalOutput(c.fn)))
			fake := faketest.New(calls(call("1", "x", `{}`)), text("done"))
			res, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi"))
			if res != nil || fake.Calls() != 1 {
				t.Fatalf("res=%+v calls=%d", res, fake.Calls())
			}
			c.check(t, err)
		})
	}
}

// --- 3.2 completion path ---

func TestStopOnFirstToolCompletesRun(t *testing.T) {
	var n int
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(ranTool(t, "weather", "Sunny", &n)), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "weather", `{}`)), text("unused"))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	res, err := runSession(t, r, s, a, "hi")
	if err != nil || res.FinalOutput != "Sunny" || fake.Calls() != 1 || n != 1 {
		t.Fatalf("res=%+v err=%v calls=%d runs=%d", res, err, fake.Calls(), n)
	}
	if v, err := agent.FinalOutputAs[string](res); err != nil || v != "Sunny" {
		t.Fatalf("value = %q, %v", v, err)
	}
	h := loadAll(t, s)
	if got := kinds(h.Items); got != "u:hi c:1 r:1 a:Sunny" {
		t.Fatalf("history = %s", got)
	}
	last := h.Items[len(h.Items)-1]
	if last.ID != "" || last.Annotations != nil || !faketest.SameItem(*res.FinalItem, last) {
		t.Fatalf("final item = %+v, history = %+v", *res.FinalItem, last)
	}
	res.FinalItem.Text = "changed"
	if loadAll(t, s).Items[3].Text != "Sunny" {
		t.Fatal("final item is not a copy")
	}
}

func TestStopOnFirstToolRunsWholeBatch(t *testing.T) {
	for _, conc := range []int{1, 2} {
		t.Run(fmt.Sprint("concurrency=", conc), func(t *testing.T) {
			var y int
			var a *agent.Agent
			if conc == 1 {
				var x int
				a = mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(ranTool(t, "x", "x", &x), ranTool(t, "y", "y", &y)),
					agent.WithToolUseBehavior(agent.StopOnFirstTool()))
			} else {
				// y finishes before x returns.
				base := reverseOrderAgent(t)
				a = mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(base.Tools()...), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
				y = 1
			}
			fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)))
			r := mustRunner(t, WithProvider(fake), WithToolConcurrency(conc))
			s := session.NewMemory()
			res, err := runSession(t, r, s, a, "hi")
			if err != nil || res.FinalOutput != "x" || fake.Calls() != 1 || y != 1 {
				t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
			}
			if got := kinds(loadAll(t, s).Items); got != "u:hi c:1 c:2 r:1 r:2 a:x" {
				t.Fatalf("history = %s", got)
			}
			assertNoLeftoverGoroutines(t)
		})
	}
}

func TestStopAtToolsPicksNamedTool(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "log", "logged"), valTool(t, "lookup", "found")),
		agent.WithToolUseBehavior(agent.StopAtTools("lookup")))
	fake := faketest.New(calls(call("1", "log", `{}`), call("2", "lookup", `{}`)), calls(call("3", "log", `{}`)), text("done"))
	r := mustRunner(t, WithProvider(fake))
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "found" || fake.Calls() != 1 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
	fake = faketest.New(calls(call("1", "log", `{}`)), text("done"))
	res, err = mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "done" || fake.Calls() != 2 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
}

func TestStopOnFirstToolErrorResults(t *testing.T) {
	x := strTool(t, "x", "", errors.New("boom"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(x, valTool(t, "y", "Y")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)))
	r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if res, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil || res.FinalOutput != "Y" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	fake = faketest.New(calls(call("1", "x", `{}`)), text("done"))
	r = mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if res, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil || res.FinalOutput != "done" || fake.Calls() != 2 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

func TestAbortedBatchSkipsBehavior(t *testing.T) {
	called := false
	fn := func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
		called = true
		return agent.ToolUseDecision{Final: true}, nil
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(strTool(t, "x", "", errors.New("boom"))), agent.WithToolUseBehavior(agent.ToolsToFinalOutput(fn)))
	fake := faketest.New(calls(call("1", "x", `{}`)))
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, tool.ErrExecution) || called {
		t.Fatalf("err=%v called=%v", err, called)
	}
}

func TestToolsFuncSeamFinalOutput(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(faketest.New()))
	step := func(context.Context, *runState) (stepResult, error) {
		return stepResult{kind: stepContinue, calls: []items.FunctionCall{call("1", "x", `{}`)}, responseID: "resp_1"}, nil
	}
	tools := func(context.Context, *runState, stepResult) (toolsOutcome, error) {
		return toolsOutcome{final: true, output: "seam"}, nil
	}
	res, err := r.runLoop(context.Background(), r.newRootState(a, "hi"), step, tools)
	if err != nil || res.FinalOutput != "seam" || res.FinalItem.Text != "seam" || res.LastResponseID != "" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

// --- 3.3 structured Agents, guardrails, hooks ---

type weather struct {
	Temp int `json:"temp"`
}

func weatherType(t *testing.T) *output.Type {
	t.Helper()
	ot, err := output.TypeOf[weather](json.RawMessage(`{"type":"object","properties":{"temp":{"type":"integer"}},"required":["temp"],"additionalProperties":false}`))
	if err != nil {
		t.Fatal(err)
	}
	return ot
}

func TestStructuredToolFinalOutput(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(weatherType(t)),
		agent.WithTools(valTool(t, "w", weather{Temp: 21})), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "w", `{}`)))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != `{"temp":21}` || res.FinalItem.Text != `{"temp":21}` {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	if v, err := agent.FinalOutputAs[weather](res); err != nil || v.Temp != 21 {
		t.Fatalf("value = %+v, %v", v, err)
	}

	b := mustAgent(t, "B", agent.WithModel("m"), agent.WithOutputType(weatherType(t)),
		agent.WithTools(valTool(t, "w", "warm")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake = faketest.New(calls(call("1", "w", `{}`)))
	s := session.NewMemory()
	res, err = runSession(t, mustRunner(t, WithProvider(fake)), s, b, "hi")
	var fe *output.Error
	if res != nil || !errors.As(err, &fe) || len(loadAll(t, s).Items) != 0 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

func TestToolFinalOutputGuardrailAndHooks(t *testing.T) {
	trip, err := guardrail.OutputOf("no_sunny", func(_ context.Context, in guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: in.Output == "Sunny"}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	var log hookLog
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")), agent.WithOutputGuardrails(trip),
		agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "w", `{}`)))
	s := session.NewMemory()
	r := mustRunner(t, WithProvider(fake), WithRunHooks(log.hooks("run")))
	if _, err := runSession(t, r, s, a, "hi"); !errors.Is(err, guardrail.ErrOutputTripwire) {
		t.Fatalf("err = %v", err)
	}
	if len(loadAll(t, s).Items) != 0 || slices.ContainsFunc(log.entries(), func(e string) bool { return strings.Contains(e, "agent_end") }) {
		t.Fatalf("log = %v", log.entries())
	}

	var log2 hookLog
	b := mustAgent(t, "B", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Rainy")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake = faketest.New(calls(call("1", "w", `{}`)))
	r = mustRunner(t, WithProvider(fake), WithRunHooks(log2.hooks("run")))
	if _, err := r.Run(context.Background(), b, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	var tail []string
	for _, e := range log2.entries() {
		if strings.Contains(e, "tool_") || strings.Contains(e, "agent_end") {
			tail = append(tail, e)
		}
	}
	if len(tail) != 3 || !strings.Contains(tail[0], "tool_start") || !strings.Contains(tail[1], "tool_end") ||
		!strings.Contains(tail[2], "agent_end") || !strings.Contains(tail[2], "Rainy") {
		t.Fatalf("hooks = %v", tail)
	}
}

// --- 3.4 budgets and execution structure ---

func TestToolFinalOutputOnLastTurn(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "w", `{}`)))
	res, err := mustRunner(t, WithProvider(fake), WithMaxTurns(1)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "Sunny" || res.Turns != 1 || res.RootTurns != 1 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}

func TestToolUseBehaviorFollowsHandoff(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("h", "transfer_to_b", `{}`)), calls(call("1", "w", `{}`)), text("done"))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "done" || fake.Calls() != 3 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}

	// The destination's behavior applies after a handoff.
	c := mustAgent(t, "C", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	d := mustAgent(t, "D", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(c)))
	fake = faketest.New(calls(call("h", "transfer_to_c", `{}`)), calls(call("1", "w", `{}`)), text("done"))
	res, err = mustRunner(t, WithProvider(fake)).Run(context.Background(), d, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "Sunny" || fake.Calls() != 2 || res.LastAgent != c {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
}

func TestToolUseBehaviorInNestedExecution(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(valTool(t, "n", 42)), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
	fake := faketest.New(
		calls(call("1", "ask_c", `{"input":"q"}`)),
		calls(call("2", "n", `{}`)),
		text("parent done"),
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "parent done" || len(requestsFor(fake, "c")) != 1 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	if got := toolResults(requestsFor(fake, "p")[1]); !slices.Equal(got, []string{`1="42"`}) {
		t.Fatalf("parent results = %v", got)
	}

	// In the parent, an AgentTool result can be the stopping result.
	child2 := mustAgent(t, "C", agent.WithModel("c"))
	parent2 := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child2, agent.WithAgentToolName("ask_c"))),
		agent.WithToolUseBehavior(agent.StopAtTools("ask_c")))
	fake = faketest.New(calls(call("1", "ask_c", `{"input":"q"}`)), text("All clear"))
	res, err = mustRunner(t, WithProvider(fake)).Run(context.Background(), parent2, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "All clear" || fake.Calls() != 2 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
}

// --- 3.5 streaming, Sessions, chaining ---

func TestToolFinalOutputStream(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "w", `{}`)))
	evs := collect(mustStream(t, mustRunner(t, WithProvider(fake)), a, "hi"))
	assertOrder(t, evs,
		"agent:A",
		"item:tool_called:1:function",
		"item:tool_output:1:function",
		"item:message_output_created:Sunny",
		"finished:Sunny")
}

func TestToolFinalOutputSessionContinues(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "w", `{}`)), text("again"))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	if _, err := runSession(t, r, s, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if _, err := runSession(t, r, s, a, "more"); err != nil {
		t.Fatal(err)
	}
	if got := kinds(fake.Requests()[1].Items); got != "u:hi c:1 r:1 a:Sunny u:more" {
		t.Fatalf("second request = %s", got)
	}
}

func TestToolFinalOutputClearsResponseID(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(valTool(t, "w", "Sunny")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.NewChaining(resp(faketest.WithID("resp_2", faketest.CallsResponse(call("1", "w", `{}`)))))
	res, err := mustRunner(t, WithProvider(fake), WithResponseChaining()).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "Sunny" || res.LastResponseID != "" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
}
