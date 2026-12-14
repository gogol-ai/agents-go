package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// routedProvider replays scripted responses per model name, so tests can
// script a parent and its nested executions independently. It records every
// request in arrival order.
func routedProvider(scripts map[string][]faketest.Response) *faketest.Provider {
	var mu sync.Mutex
	next := map[string]int{}
	return faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		mu.Lock()
		list, i := scripts[req.Model], next[req.Model]
		if i >= len(list) {
			mu.Unlock()
			return model.Response{}, fmt.Errorf("%w for model %q", faketest.ErrExhausted, req.Model)
		}
		next[req.Model]++
		r := list[i]
		mu.Unlock()
		if r.Started != nil {
			close(r.Started)
		}
		if r.WaitForCancel {
			<-ctx.Done()
			return model.Response{}, ctx.Err()
		}
		if r.Err != nil {
			return model.Response{}, r.Err
		}
		return r.Response, nil
	})
}

func resp(r model.Response) faketest.Response { return faketest.Response{Response: r} }
func text(s string) faketest.Response         { return resp(faketest.TextResponse(s)) }
func calls(cs ...items.FunctionCall) faketest.Response {
	return resp(faketest.CallsResponse(cs...))
}

// requestsFor returns the recorded requests whose model is model.
func requestsFor(f *faketest.Provider, modelName string) []model.Request {
	var out []model.Request
	for _, r := range f.Requests() {
		if r.Model == modelName {
			out = append(out, r)
		}
	}
	return out
}

// family is a parent P whose AgentTool "ask_c" targets child C. P has the
// function tool "p_tool" and C has "c_tool"; both count their runs.
type family struct {
	p, c         *agent.Agent
	pTool, cTool atomic.Int32
}

func newFamily(t *testing.T, childOpts ...agent.Option) *family {
	t.Helper()
	f := &family{}
	f.c = mustAgent(t, "C", append([]agent.Option{agent.WithModel("c"), agent.WithInstructions("SECRET-C"),
		agent.WithTools(countingTool(t, "c_tool", &f.cTool))}, childOpts...)...)
	f.p = mustAgent(t, "P", agent.WithModel("p"), agent.WithInstructions("be P"),
		agent.WithTools(countingTool(t, "p_tool", &f.pTool)),
		agent.WithAgentTools(mustAgentTool(t, f.c, agent.WithAgentToolName("ask_c"))))
	return f
}

func runWith(t *testing.T, fake *faketest.Provider, a *agent.Agent, input string, opts ...Option) (*agent.Result, error) {
	t.Helper()
	return mustRunner(t, append([]Option{WithProvider(fake)}, opts...)...).Run(context.Background(), a, items.UserMessage(input))
}

var policies = map[string]ToolErrorAction{"abort": AbortExecution, "as-result": ReturnErrorToModel}

// --- loop seam: turn admission ---

func TestLoopNestedTurnAdmission(t *testing.T) {
	r := loopRunner(t, 3)
	a := mustAgent(t, "a", agent.WithModel("m"))

	// Depth reserves nothing: a child can use the final total turn.
	step, n := scriptedSteps(contStep, contStep, stepResult{kind: stepCompleted})
	s := r.newRootState(a, "hi")
	s.depth = 1
	if res, err := r.runLoop(context.Background(), s, step, noTools); err != nil || res.Turns != 3 || *n != 3 || s.budget.turns != 3 {
		t.Fatalf("err = %v, steps = %d, turns = %d", err, *n, s.budget.turns)
	}

	// depth 1 completing on its second turn is allowed and reports budget turns.
	step, _ = scriptedSteps(contStep, stepResult{kind: stepCompleted, output: "ok"})
	s = r.newRootState(a, "hi")
	s.depth = 1
	res, err := r.runLoop(context.Background(), s, step, noTools)
	if err != nil || res.Turns != 2 || s.turn != 2 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}

	// Refused at model admission after the shared total is consumed.
	step, n = scriptedSteps(stepResult{kind: stepCompleted})
	s = r.newRootState(a, "hi")
	s.depth = 1
	s.budget.turns = 3
	if _, err := r.runLoop(context.Background(), s, step, noTools); !errors.Is(err, ErrTotalTurnsExceeded) || *n != 0 {
		t.Fatalf("err = %v, steps = %d", err, *n)
	}

	// A handoff is recorded before a later model admission fails.
	b := mustAgent(t, "b", agent.WithModel("m"))
	ha := mustAgent(t, "ha", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
	step, _ = scriptedSteps(contStep, handoffStep(ha, "h", "transfer_to_b"))
	s = r.newRootState(ha, "hi")
	s.depth = 1
	s.budget.turns = 1
	if _, err := r.runLoop(context.Background(), s, step, noTools); !errors.Is(err, ErrTotalTurnsExceeded) || s.current != b {
		t.Fatalf("err = %v, current = %s", err, s.current.Name())
	}
}

// --- 4.4 tool call budget ---

func TestToolCallBudget(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	three := calls(hcall("1", "t"), hcall("2", "t"), hcall("3", "t"))

	fake := routedProvider(map[string][]faketest.Response{"m": {three, text("never")}})
	_, err := runWith(t, fake, a, "hi", WithMaxToolCalls(2))
	if !errors.Is(err, ErrToolCallBudgetExceeded) || !errors.Is(err, tool.ErrLimitExceeded) || n.Load() != 0 || fake.Calls() != 1 {
		t.Fatalf("err = %v, handler runs = %d, model calls = %d", err, n.Load(), fake.Calls())
	}

	fake = routedProvider(map[string][]faketest.Response{"m": {three, text("done")}})
	if res, err := runWith(t, fake, a, "hi", WithMaxToolCalls(3)); err != nil || res.FinalOutput != "done" || n.Load() != 3 {
		t.Fatalf("exact fit: res = %+v, err = %v, runs = %d", res, err, n.Load())
	}

	// Budget is cumulative across turns.
	n.Store(0)
	fake = routedProvider(map[string][]faketest.Response{"m": {calls(hcall("1", "t")), calls(hcall("2", "t"), hcall("3", "t")), text("x")}})
	if _, err := runWith(t, fake, a, "hi", WithMaxToolCalls(2)); !errors.Is(err, ErrToolCallBudgetExceeded) || n.Load() != 1 {
		t.Fatalf("cumulative: err = %v, runs = %d", err, n.Load())
	}

	// Handoffs consume no tool budget.
	n.Store(0)
	dest := mustAgent(t, "d", agent.WithModel("d"), agent.WithTools(countingTool(t, "t", &n)))
	src := mustAgent(t, "s", agent.WithModel("s"), agent.WithHandoffs(agent.HandoffTo(dest)))
	fake = routedProvider(map[string][]faketest.Response{
		"s": {calls(hcall("h", "transfer_to_d"))},
		"d": {calls(hcall("1", "t")), text("ok")},
	})
	if res, err := runWith(t, fake, src, "hi", WithMaxToolCalls(1)); err != nil || res.FinalOutput != "ok" {
		t.Fatalf("handoff counted: res = %+v, err = %v", res, err)
	}
}

// --- 4.5 Turns without AgentTools ---

func TestTurnsWithoutAgentToolsUnchanged(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := routedProvider(map[string][]faketest.Response{"m": {calls(hcall("1", "t")), calls(hcall("2", "t")), text("ok")}})
	if res, err := runWith(t, fake, a, "hi"); err != nil || res.Turns != 3 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
}

// --- 5.1 dispatch and mixed batches ---

func TestMixedBatchOrderAndValidation(t *testing.T) {
	var log []string
	var mu sync.Mutex
	logTool := func(name string) *tool.Function {
		fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
			func(context.Context, map[string]any) (string, error) {
				mu.Lock()
				log = append(log, name)
				mu.Unlock()
				return name, nil
			})
		if err != nil {
			t.Fatal(err)
		}
		return fnTool
	}
	child := mustAgent(t, "C", agent.WithModel("c"))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithTools(logTool("f1"), logTool("f2")),
		agent.WithAgentTools(mustAgentTool(t, child)))

	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(hcall("1", "f1"), atcall("2", "c", "task"), hcall("3", "f2")), text("done")},
		"c": {text("child answer")},
	})
	res, err := runWith(t, fake, parent, "hi")
	if err != nil || res.FinalOutput != "done" || res.Turns != 3 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if fmt.Sprint(log) != "[f1 f2]" {
		t.Fatalf("log = %v", log)
	}
	order := []string{}
	for _, r := range fake.Requests() {
		order = append(order, r.Model)
	}
	if fmt.Sprint(order) != "[p c p]" {
		t.Fatalf("model order = %v", order)
	}
	list := requestsFor(fake, "p")[1].Items
	if list[4].ToolResult.CallID != "1" || list[5].ToolResult.CallID != "2" ||
		list[5].ToolResult.Output != `"child answer"` || list[6].ToolResult.CallID != "3" {
		t.Fatalf("results = %+v", list[4:])
	}

	// An invalid call anywhere in the batch prevents every call, including
	// the AgentTool, from running.
	log = nil
	fake = routedProvider(map[string][]faketest.Response{
		"p": {calls(hcall("1", "f1"), atcall("2", "c", "task"), hcall("3", "nope"))},
		"c": {text("never")},
	})
	if _, err := runWith(t, fake, parent, "hi"); !errors.Is(err, ErrToolNotFound) || len(log) != 0 || len(requestsFor(fake, "c")) != 0 {
		t.Fatalf("err = %v, log = %v", err, log)
	}
}

func TestAgentToolMixedWithHandoffIsAmbiguous(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"))
	dest := mustAgent(t, "D", agent.WithModel("d"))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child)), agent.WithHandoffs(agent.HandoffTo(dest)))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "c", "x"), hcall("2", "transfer_to_d"))},
	})
	if _, err := runWith(t, fake, parent, "hi"); !errors.Is(err, agent.ErrAmbiguousHandoff) || fake.Calls() != 1 {
		t.Fatalf("err = %v, calls = %d", err, fake.Calls())
	}
}

func TestAgentToolInvalidArgumentsRejected(t *testing.T) {
	f := newFamily(t)
	for _, args := range []string{`{}`, `{"input":1}`, `{"input":"x","extra":true}`, `[]`} {
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(items.FunctionCall{ID: "1", Name: "ask_c", Arguments: json.RawMessage(args)})},
			"c": {text("never")},
		})
		_, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
		var ae *tool.ArgumentsError
		if !errors.As(err, &ae) || ae.Tool != "ask_c" || ae.CallID != "1" || len(requestsFor(fake, "c")) != 0 {
			t.Errorf("%s: err = %v", args, err)
		}
	}
}

// --- 5.2 depth limit ---

func TestAgentToolDepthLimit(t *testing.T) {
	var gcTool atomic.Int32
	grand := mustAgent(t, "G", agent.WithModel("g"))
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(countingTool(t, "c_tool", &gcTool)),
		agent.WithAgentTools(mustAgentTool(t, grand)))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child)))
	for name, policy := range policies {
		gcTool.Store(0)
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "c", "task")), text("never")},
			"c": {calls(hcall("x", "c_tool"), atcall("y", "g", "sub")), text("never")},
			"g": {text("never")},
		})
		_, err := runWith(t, fake, parent, "hi", WithMaxAgentToolDepth(1), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
		if !errors.Is(err, ErrAgentToolDepthExceeded) || errors.Is(err, ErrAgentToolFailed) {
			t.Fatalf("%s: err = %v", name, err)
		}
		if gcTool.Load() != 0 || len(requestsFor(fake, "g")) != 0 || len(requestsFor(fake, "p")) != 1 {
			t.Fatalf("%s: batch ran (tool=%d) or models invoked: %d requests", name, gcTool.Load(), fake.Calls())
		}
	}
	// Depth 2 allows the grandchild.
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "c", "task")), text("top")},
		"c": {calls(atcall("y", "g", "sub")), text("mid")},
		"g": {text("leaf")},
	})
	if res, err := runWith(t, fake, parent, "hi", WithMaxAgentToolDepth(2)); err != nil || res.FinalOutput != "top" || res.Turns != 5 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
}

// --- 5.3 nested invocation and isolation ---

func TestAgentToolNestedExecutionIsolation(t *testing.T) {
	f := newFamily(t)
	note := "Delegating."
	tc := atcall("c1", "ask_c", "summarize SECRET-TASK")
	fake := routedProvider(map[string][]faketest.Response{
		"p": {
			calls(hcall("p1", "p_tool")),
			resp(model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &note}, {Kind: model.OutputFunctionCall, ToolCall: &tc}}}),
			text("final from P"),
		},
		// The child reuses the parent's call ID "p1": IDs are per execution.
		"c": {calls(hcall("p1", "c_tool")), text("child result")},
	})
	res, err := runWith(t, fake, f.p, "start")
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "final from P" || res.LastAgent != f.p || res.AgentID != f.p.ID() || res.Turns != 5 {
		t.Fatalf("res = %+v", res)
	}
	if f.pTool.Load() != 1 || f.cTool.Load() != 1 {
		t.Fatalf("tools: p=%d c=%d", f.pTool.Load(), f.cTool.Load())
	}

	cReqs := requestsFor(fake, "c")
	if len(cReqs) != 2 {
		t.Fatalf("child requests = %d", len(cReqs))
	}
	first := cReqs[0]
	if len(first.Items) != 1 || !faketest.SameItem(first.Items[0], items.Item{Kind: items.ItemUser, Text: "summarize SECRET-TASK"}) {
		t.Fatalf("child first request items = %+v", first.Items)
	}
	if first.Instructions != "SECRET-C" || fmt.Sprint(toolNames(first.Tools)) != "[c_tool]" {
		t.Fatalf("child request config = %q %v", first.Instructions, toolNames(first.Tools))
	}

	pReqs := requestsFor(fake, "p")
	if len(pReqs) != 3 {
		t.Fatalf("parent requests = %d", len(pReqs))
	}
	for _, r := range pReqs {
		if r.Instructions != "be P" || fmt.Sprint(toolNames(r.Tools)) != "[p_tool ask_c]" {
			t.Fatalf("parent request config = %q %v", r.Instructions, toolNames(r.Tools))
		}
	}
	// Parent history: user, p1 call+result, note, c1 call, c1 result. No
	// child items.
	list := pReqs[2].Items
	want := []items.Kind{items.ItemUser, items.ItemToolCall, items.ItemToolResult, items.ItemAssistant, items.ItemToolCall, items.ItemToolResult}
	if len(list) != len(want) {
		t.Fatalf("parent history = %+v", list)
	}
	for i, k := range want {
		if list[i].Kind != k {
			t.Fatalf("item %d = %s, want %s", i, list[i].Kind, k)
		}
	}
	last := list[5].ToolResult
	if list[4].ToolCall.ID != "c1" || last.CallID != "c1" || last.IsError || last.Output != `"child result"` {
		t.Fatalf("agent tool result = %+v", last)
	}
}

// --- 5.4 output encoding ---

func TestEncodeAgentToolOutput(t *testing.T) {
	for in, want := range map[string]string{
		"plain":          `"plain"`,
		"":               `""`,
		`<b>&"q"` + "\n": `"<b>&\"q\"\n"`,
		"unicode ✓ – 日本": `"unicode ✓ – 日本"`,
	} {
		got, err := encodeAgentToolOutput("t", in)
		if err != nil || got != want {
			t.Errorf("%q: got %s, %v; want %s", in, got, err, want)
		}
		var back string
		if json.Unmarshal([]byte(got), &back) != nil || back != in {
			t.Errorf("%q: round trip = %q", in, back)
		}
	}
	if _, err := encodeAgentToolOutput("t", strings.Repeat("a", tool.MaxOutputBytes)); !errors.Is(err, tool.ErrLimitExceeded) {
		t.Fatalf("oversized: %v", err)
	}
}

func TestAgentToolOutputInRun(t *testing.T) {
	for name, tt := range map[string]struct{ child, want string }{
		"empty": {"", `""`},
		"html":  {"<a href='x'>&</a>", `"<a href='x'>&</a>"`},
	} {
		f := newFamily(t)
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("ok")},
			"c": {text(tt.child)},
		})
		if _, err := runWith(t, fake, f.p, "hi"); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		r := requestsFor(fake, "p")[1].Items[2].ToolResult
		if r.Output != tt.want || r.IsError {
			t.Errorf("%s: result = %+v", name, r)
		}
	}
	for name, policy := range policies {
		f := newFamily(t)
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("never")},
			"c": {text(strings.Repeat("a", tool.MaxOutputBytes))},
		})
		_, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
		if !errors.Is(err, tool.ErrLimitExceeded) || errors.Is(err, ErrAgentToolFailed) || len(requestsFor(fake, "p")) != 1 {
			t.Fatalf("%s oversized: err = %v", name, err)
		}
	}
}

// --- 6.1 error classification ---

// tooManyCalls returns one call more than a response may carry.
func tooManyCalls() []items.FunctionCall {
	cs := make([]items.FunctionCall, maxToolCallsPerResponse+1)
	for i := range cs {
		cs[i] = hcall(fmt.Sprintf("c%d", i), "c_tool")
	}
	return cs
}

func TestAgentToolNestedFailures(t *testing.T) {
	errBoom := errors.New("boom")
	typed := &providerError{Code: 503}
	failing, err := tool.FunctionOf("c_fail", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "", errBoom })
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		child    []faketest.Response
		cause    error
		policies []ToolErrorAction
	}{
		"invalid response": {[]faketest.Response{resp(model.Response{})}, model.ErrInvalidResponse, nil},
		"provider error":   {[]faketest.Response{{Err: typed}}, nil, nil},
		"ambiguous handoff": {[]faketest.Response{calls(hcall("1", "transfer_to_d"), hcall("2", "c_tool"))},
			agent.ErrAmbiguousHandoff, nil},
		"tool error under abort": {[]faketest.Response{calls(hcall("1", "c_fail"))}, errBoom,
			[]ToolErrorAction{AbortExecution}},
		"unknown nested tool": {[]faketest.Response{calls(hcall("1", "nope"))}, ErrToolNotFound, nil},
		// Protocol violations of the nested model abort the nested execution
		// whatever its policy, and are AgentTool failures for the parent.
		"duplicate nested call ID": {[]faketest.Response{calls(hcall("1", "c_tool"), hcall("1", "c_tool"))},
			ErrDuplicateToolCall, nil},
		"nested per-response call limit": {[]faketest.Response{calls(tooManyCalls()...)}, tool.ErrLimitExceeded, nil},
		"invalid nested JSON arguments": {[]faketest.Response{calls(call("1", "c_tool", `{"a":`))},
			model.ErrInvalidResponse, nil},
	}
	for name, tc := range cases {
		ps := tc.policies
		if ps == nil {
			ps = []ToolErrorAction{AbortExecution, ReturnErrorToModel}
		}
		for _, policy := range ps {
			f := newFamily(t, agent.WithTools(failing), agent.WithHandoffs(agent.HandoffTo(mustAgent(t, "D", agent.WithModel("d")))))
			fake := routedProvider(map[string][]faketest.Response{
				"p": {calls(atcall("1", "ask_c", "x")), text("recovered")},
				"c": tc.child,
			})
			res, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if policy == AbortExecution {
				if res != nil || !errors.Is(err, tool.ErrExecution) || !errors.Is(err, ErrAgentToolFailed) {
					t.Errorf("%s/abort: err = %v", name, err)
					continue
				}
				if tc.cause != nil && !errors.Is(err, tc.cause) {
					t.Errorf("%s/abort: cause lost: %v", name, err)
				}
				var pe *providerError
				if name == "provider error" && (!errors.As(err, &pe) || pe.Code != 503) {
					t.Errorf("%s/abort: provider error type lost: %v", name, err)
				}
				if len(requestsFor(fake, "p")) != 1 {
					t.Errorf("%s/abort: parent invoked again", name)
				}
				continue
			}
			if err != nil || res.FinalOutput != "recovered" {
				t.Errorf("%s/as-result: res = %+v, err = %v", name, res, err)
				continue
			}
			r := requestsFor(fake, "p")[1].Items[2].ToolResult
			if !r.IsError || r.Output != toolErrorOutput || r.CallID != "1" {
				t.Errorf("%s/as-result: result = %+v", name, r)
			}
		}
	}
}

func TestAgentToolFatalLimitsUnderBothPolicies(t *testing.T) {
	for pname, policy := range policies {
		t.Run(pname, func(t *testing.T) {
			// Turns: the child may execute its final-turn tool before admission fails.
			f := newFamily(t)
			fake := routedProvider(map[string][]faketest.Response{
				"p": {calls(atcall("1", "ask_c", "x")), text("never")},
				"c": {calls(hcall("a", "c_tool")), calls(hcall("b", "c_tool")), calls(hcall("c", "c_tool"))},
			})
			_, err := runWith(t, fake, f.p, "hi", WithMaxTurns(4), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if !errors.Is(err, ErrTotalTurnsExceeded) || errors.Is(err, ErrAgentToolFailed) {
				t.Fatalf("turns: err = %v", err)
			}
			// Turn 1 parent, turns 2-4 child; all three tool calls execute.
			if f.cTool.Load() != 3 || fake.Calls() != 4 {
				t.Fatalf("turns: tool runs = %d, model calls = %d", f.cTool.Load(), fake.Calls())
			}

			// Tool calls: the nested batch exceeds the shared budget.
			f = newFamily(t)
			fake = routedProvider(map[string][]faketest.Response{
				"p": {calls(atcall("1", "ask_c", "x")), text("never")},
				"c": {calls(hcall("a", "c_tool"), hcall("b", "c_tool")), text("never")},
			})
			_, err = runWith(t, fake, f.p, "hi", WithMaxToolCalls(2), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if !errors.Is(err, ErrToolCallBudgetExceeded) || errors.Is(err, ErrAgentToolFailed) || f.cTool.Load() != 0 {
				t.Fatalf("tool calls: err = %v, runs = %d", err, f.cTool.Load())
			}
		})
	}
}

// --- 6.2 failure reported as a result ---

func TestAgentToolFailureAsResultCountsTurns(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "x")), text("parent finished")},
		"c": {calls(hcall("a", "c_tool")), resp(model.Response{})},
	})
	res, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if err != nil || res.FinalOutput != "parent finished" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	// Parent 2 turns + both child invocations, including the invalid response.
	if res.Turns != 4 || res.RootTurns != 2 {
		t.Fatalf("turns = %+v, want total 4, root 2", res)
	}
	r := requestsFor(fake, "p")[1].Items[2].ToolResult
	if *r != (items.FunctionResult{CallID: "1", Output: `{"error":"tool execution failed"}`, IsError: true}) {
		t.Fatalf("result = %+v", r)
	}
}

// --- 6.3 confidentiality ---

func TestAgentToolErrorsDoNotLeak(t *testing.T) {
	secrets := []string{"SECRET-TASK", "SECRET-C", "SECRET-OUT"}
	input := "SECRET-TASK"
	cases := map[string]struct {
		scripts map[string][]faketest.Response
		opts    []Option
	}{
		"arguments": {map[string][]faketest.Response{"p": {calls(items.FunctionCall{ID: "1", Name: "ask_c",
			Arguments: json.RawMessage(`{"input":"SECRET-TASK","extra":"SECRET-OUT"}`)})}}, nil},
		"depth": {map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", input))},
			"c": {calls(atcall("2", "ask_g", input))},
		}, []Option{WithMaxAgentToolDepth(1)}},
		"budget": {map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", input))},
			"c": {calls(hcall("a", "c_tool"), hcall("b", "c_tool"))},
		}, []Option{WithMaxToolCalls(2)}},
		"turns": {map[string][]faketest.Response{"p": {calls(atcall("1", "ask_c", input))}}, []Option{WithMaxTurns(2)}},
		"nested failure": {map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", input))},
			"c": {calls(hcall("1", "transfer_to_g"), hcall("2", "c_tool"))},
		}, nil},
		"oversized output": {map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", input))},
			"c": {text("SECRET-OUT" + strings.Repeat("a", tool.MaxOutputBytes))},
		}, nil},
	}
	for name, tc := range cases {
		g := mustAgent(t, "G", agent.WithModel("g"))
		f := newFamily(t, agent.WithAgentTools(mustAgentTool(t, g, agent.WithAgentToolName("ask_g"))),
			agent.WithHandoffs(agent.HandoffTo(g)))
		_, err := runWith(t, routedProvider(tc.scripts), f.p, input, tc.opts...)
		if err == nil {
			t.Fatalf("%s: expected error", name)
		}
		assertNoLeak(t, err, secrets...)
	}

	// Unbound target, reported before any model call.
	ref := agent.NewRef("Unbound")
	at, _ := agent.NewAgentToolRef(ref)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructions("SECRET-C"), agent.WithAgentTools(at))
	fake := routedProvider(nil)
	_, err := runWith(t, fake, a, input)
	if !errors.Is(err, agent.ErrInvalidAgentTool) || fake.Calls() != 0 {
		t.Fatalf("unbound: err = %v", err)
	}
	assertNoLeak(t, err, secrets...)
}

// --- 7.1 graph validation ---

func TestValidateAgentGraph(t *testing.T) {
	// A cycle mixing handoffs and AgentTools terminates.
	bRef := agent.NewRef("B")
	toB, _ := agent.NewAgentToolRef(bRef)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithAgentTools(toB))
	b := mustAgent(t, "B", agent.WithModel("m"), agent.WithRef(bRef), agent.WithHandoffs(agent.HandoffTo(a)))
	if err := validateAgentGraph(a, nil); err != nil {
		t.Fatal(err)
	}
	if err := validateAgentGraph(b, nil); err != nil {
		t.Fatal(err)
	}

	// An unbound AgentTool ref two hops away fails before any provider call.
	far := agent.NewRef("Far")
	farTool, _ := agent.NewAgentToolRef(far)
	hop2 := mustAgent(t, "Hop2", agent.WithModel("m"), agent.WithAgentTools(farTool))
	hop1 := mustAgent(t, "Hop1", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(hop2)))
	root := mustAgent(t, "Root", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, hop1)))
	fake := routedProvider(nil)
	if _, err := runWith(t, fake, root, "hi"); !errors.Is(err, agent.ErrInvalidAgentTool) || fake.Calls() != 0 {
		t.Fatalf("err = %v, calls = %d", err, fake.Calls())
	}

	// Unbound handoff refs reached through an AgentTool still report ErrInvalidHandoff.
	hRef := agent.NewRef("Nowhere")
	viaTool := mustAgent(t, "V", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(hRef)))
	root2 := mustAgent(t, "R2", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, viaTool)))
	if err := validateAgentGraph(root2, nil); !errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("err = %v", err)
	}
}

// --- 8.1 integration ---

func TestAgentToolChildHandsOff(t *testing.T) {
	d := mustAgent(t, "D", agent.WithModel("d"), agent.WithInstructions("be D"))
	f := newFamily(t, agent.WithHandoffs(agent.HandoffTo(d)))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "x")), text("P done")},
		"c": {calls(hcall("h", "transfer_to_d"))},
		"d": {text("answer from D")},
	})
	res, err := runWith(t, fake, f.p, "hi")
	if err != nil || res.FinalOutput != "P done" || res.LastAgent != f.p || res.Turns != 4 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if r := requestsFor(fake, "p")[1].Items[2].ToolResult; r.Output != `"answer from D"` {
		t.Fatalf("result = %+v", r)
	}
	// D received the child's history (user task + transfer), not the parent's.
	dReq := requestsFor(fake, "d")[0]
	if len(dReq.Items) != 3 || dReq.Items[0].Text != "x" || dReq.Instructions != "be D" {
		t.Fatalf("D request = %+v", dReq)
	}
}

func TestAgentToolInvokedTwiceFreshHistories(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "first")), calls(atcall("2", "ask_c", "second")), text("both")},
		"c": {text("r1"), text("r2")},
	})
	res, err := runWith(t, fake, f.p, "hi")
	if err != nil || res.FinalOutput != "both" || res.Turns != 5 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	cReqs := requestsFor(fake, "c")
	if len(cReqs) != 2 || len(cReqs[0].Items) != 1 || cReqs[0].Items[0].Text != "first" ||
		len(cReqs[1].Items) != 1 || cReqs[1].Items[0].Text != "second" {
		t.Fatalf("child requests = %+v", cReqs)
	}
}

// --- 8.2 budgets ---

func TestAgentToolTurnBudget(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "x")), text("done")},
		"c": {text("child")},
	})
	if res, err := runWith(t, fake, f.p, "hi", WithMaxTurns(3)); err != nil || res.Turns != 3 {
		t.Fatalf("MaxTurns=3: res = %+v, err = %v", res, err)
	}

	f = newFamily(t)
	fake = routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "x")), text("never")},
		"c": {text("never")},
	})
	_, err := runWith(t, fake, f.p, "hi", WithMaxTurns(2), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if !errors.Is(err, ErrTotalTurnsExceeded) || len(requestsFor(fake, "c")) != 1 || fake.Calls() != 2 {
		t.Fatalf("MaxTurns=2: err = %v, calls = %d", err, fake.Calls())
	}
}

func TestIsFatalNestedError(t *testing.T) {
	live := context.Background()
	done, cancel := context.WithCancel(context.Background())
	cancel()
	for _, tt := range []struct {
		ctx   context.Context
		err   error
		fatal bool
	}{
		// Context errors are fatal only when the Run's ctx is done.
		{done, fmt.Errorf("x: %w", context.Canceled), true},
		{done, fmt.Errorf("x: %w", model.ErrInvalidResponse), true},
		{live, fmt.Errorf("x: %w", context.Canceled), false},
		{live, fmt.Errorf("x: %w", context.DeadlineExceeded), false},
		{live, fmt.Errorf("x: %w", ErrMaxTurnsExceeded), false},
		{live, fmt.Errorf("x: %w", ErrTotalTurnsExceeded), true},
		{live, fmt.Errorf("x: %w", ErrToolCallBudgetExceeded), true},
		{live, fmt.Errorf("x: %w", ErrAgentToolDepthExceeded), true},
		{live, fmt.Errorf("x: %w", tool.ErrLimitExceeded), false},
		{live, fmt.Errorf("x: %w", model.ErrInvalidResponse), false},
		{live, fmt.Errorf("x: %w", tool.ErrExecution), false},
		{live, fmt.Errorf("x: %w", agent.ErrAmbiguousHandoff), false},
		{live, &providerError{Code: 1}, false},
	} {
		if got := isFatalToolError(tt.ctx, tt.err); got != tt.fatal {
			t.Errorf("ctx done=%v, %v: fatal = %v, want %v", tt.ctx.Err() != nil, tt.err, got, tt.fatal)
		}
	}
}

// A nested provider's own timeout is a nested failure, not cancellation of
// the Run: it follows the failure policy (review fix).
func TestAgentToolNestedProviderTimeoutFollowsPolicy(t *testing.T) {
	timeout := fmt.Errorf("per-request timeout: %w", context.DeadlineExceeded)
	for name, policy := range policies {
		f := newFamily(t)
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("recovered")},
			"c": {{Err: timeout}},
		})
		res, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
		if policy == ReturnErrorToModel {
			if err != nil || res.FinalOutput != "recovered" {
				t.Fatalf("%s: res = %+v, err = %v", name, res, err)
			}
			if r := requestsFor(fake, "p")[1].Items[2].ToolResult; !r.IsError || r.Output != toolErrorOutput {
				t.Fatalf("%s: result = %+v", name, r)
			}
			continue
		}
		if res != nil || !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, tool.ErrExecution) ||
			!errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
}

// AgentTool errors keep M2's single "agents:" prefix and name the tool once
// (review fix). A nested cause keeps its own prefix.
func TestAgentToolErrorPrefixes(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{"p": {calls(atcall("1", "ask_c", "x"))}})
	_, err := runWith(t, fake, f.p, "hi", WithMaxTurns(2))
	if !errors.Is(err, ErrAgentToolFailed) || strings.Count(err.Error(), "agents:") != 2 {
		t.Fatalf("child start: %v", err)
	}

	fake = routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "x"))},
		"c": {calls(atcall("2", "ask_g", "y"))},
	})
	g := mustAgent(t, "G", agent.WithModel("g"))
	f = newFamily(t, agent.WithAgentTools(mustAgentTool(t, g, agent.WithAgentToolName("ask_g"))))
	_, err = runWith(t, fake, f.p, "hi", WithMaxAgentToolDepth(1))
	if !errors.Is(err, ErrAgentToolDepthExceeded) || strings.Count(err.Error(), "agents:") != 2 {
		// One prefix from the parent's executor, one from the nested cause.
		t.Fatalf("depth: %v", err)
	}

	f = newFamily(t)
	fake = routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "ask_c", "x"))},
		"c": {{Err: &providerError{Code: 503}}},
	})
	_, err = runWith(t, fake, f.p, "hi")
	msg := err.Error()
	if strings.Count(msg, `"ask_c"`) != 1 || strings.Count(msg, "agents:") != 2 ||
		!strings.Contains(msg, `tool "ask_c" (call "1"): agent tool failed: agents: model provider failed`) {
		t.Fatalf("nested failure: %v", err)
	}
}

func TestAgentToolSharedToolBudgetAcrossNesting(t *testing.T) {
	f := newFamily(t)
	// Parent: 1 p_tool + 1 AgentTool (2). Child: 1 c_tool (3), then 1 more (4 > 3).
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(hcall("a", "p_tool"), atcall("b", "ask_c", "x")), text("never")},
		"c": {calls(hcall("c", "c_tool")), calls(hcall("d", "c_tool")), text("never")},
	})
	_, err := runWith(t, fake, f.p, "hi", WithMaxToolCalls(3), WithMaxTurns(20))
	if !errors.Is(err, ErrToolCallBudgetExceeded) || f.pTool.Load() != 1 || f.cTool.Load() != 1 {
		t.Fatalf("err = %v, p=%d c=%d", err, f.pTool.Load(), f.cTool.Load())
	}
}

// recursive returns an Agent whose model always calls its own AgentTool.
func recursive(t *testing.T) (*agent.Agent, *faketest.Provider) {
	t.Helper()
	ref := agent.NewRef("R")
	self, err := agent.NewAgentToolRef(ref)
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "R", agent.WithModel("r"), agent.WithRef(ref), agent.WithAgentTools(self))
	var n atomic.Int32
	fake := faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		return faketest.CallsResponse(atcall(fmt.Sprintf("c%d", n.Add(1)), "r", "again")), nil
	})
	return a, fake
}

func TestRecursiveAgentToolStops(t *testing.T) {
	// Depth first: depth 2 is reached after 3 model calls.
	a, fake := recursive(t)
	if _, err := runWith(t, fake, a, "go", WithMaxAgentToolDepth(2), WithMaxTurns(50)); !errors.Is(err, ErrAgentToolDepthExceeded) || fake.Calls() != 3 {
		t.Fatalf("depth: err = %v, calls = %d", err, fake.Calls())
	}
	// Without reservation, default depth 8 fails before total turn 10.
	a, fake = recursive(t)
	if _, err := runWith(t, fake, a, "go"); !errors.Is(err, ErrAgentToolDepthExceeded) || fake.Calls() != 9 {
		t.Fatalf("turns: err = %v, calls = %d", err, fake.Calls())
	}
	// Tool-call budget first.
	a, fake = recursive(t)
	if _, err := runWith(t, fake, a, "go", WithMaxToolCalls(2), WithMaxTurns(50)); !errors.Is(err, ErrToolCallBudgetExceeded) || fake.Calls() != 3 {
		t.Fatalf("tool calls: err = %v, calls = %d", err, fake.Calls())
	}
}

// --- 8.3 cancellation ---

func TestAgentToolCancelledDuringNestedModel(t *testing.T) {
	for name, policy := range policies {
		f := newFamily(t)
		started := make(chan struct{})
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x"), hcall("2", "p_tool")), text("never")},
			"c": {{WaitForCancel: true, Started: started}},
		})
		ctx, cancel := context.WithCancel(context.Background())
		go func() { <-started; cancel() }()
		r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
		res, err := r.Run(ctx, f.p, items.UserMessage("hi"))
		if res != nil || !errors.Is(err, context.Canceled) || errors.Is(err, ErrAgentToolFailed) {
			t.Fatalf("%s: res = %v, err = %v", name, res, err)
		}
		if len(requestsFor(fake, "p")) != 1 || f.pTool.Load() != 0 {
			t.Fatalf("%s: parent continued: p requests = %d, p_tool runs = %d", name, len(requestsFor(fake, "p")), f.pTool.Load())
		}
		cancel()
	}
}

// --- 8.4 concurrent root Runs ---

// treeProvider drives a self-recursive Agent: a request whose first item is
// "n:<k>:<id>" calls the AgentTool with "n:<k-1>:<id>" while k > 0, and every
// execution answers "<k>(<tool result>)" once its call has a result. Every
// execution uses call ID "c", which is valid because IDs are per execution.
func treeProvider() *faketest.Provider {
	return faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		var k, id int
		if _, err := fmt.Sscanf(req.Items[0].Text, "n:%d:%d", &k, &id); err != nil {
			return model.Response{}, err
		}
		last := req.Items[len(req.Items)-1]
		switch {
		case last.Kind == items.ItemToolResult:
			return faketest.TextResponse(fmt.Sprintf("%d(%s)", k, last.ToolResult.Output)), nil
		case k == 0:
			return faketest.TextResponse(fmt.Sprintf("leaf:%d;", id)), nil
		default:
			return faketest.CallsResponse(atcall("c", "r", fmt.Sprintf("n:%d:%d", k-1, id))), nil
		}
	})
}

func TestAgentToolConcurrentRootRuns(t *testing.T) {
	ref := agent.NewRef("R")
	self, _ := agent.NewAgentToolRef(ref)
	a := mustAgent(t, "R", agent.WithModel("r"), agent.WithRef(ref), agent.WithAgentTools(self))
	r := mustRunner(t, WithProvider(treeProvider()))

	const runs = 32
	var wg sync.WaitGroup
	errs := make(chan error, runs)
	for i := range runs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res, err := r.Run(context.Background(), a, items.UserMessage(fmt.Sprintf("n:2:%d", i)))
			if err != nil {
				errs <- err
				return
			}
			want, _ := encodeAgentToolOutput("", fmt.Sprintf("leaf:%d;", i))
			want, _ = encodeAgentToolOutput("", "1("+want+")")
			want = "2(" + want + ")"
			if res.FinalOutput != want || res.Turns != 5 || res.LastAgent != a {
				errs <- fmt.Errorf("run %d: res = %+v, want %s", i, res, want)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}
