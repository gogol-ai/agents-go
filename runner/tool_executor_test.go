package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"runtime"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// recordingTool returns a tool over map[string]any that logs the call order
// into *log and returns fn's result.
func recordingTool(t *testing.T, name string, log *[]string, fn func(ctx context.Context, in map[string]any) (any, error)) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "test tool "+name, json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, in map[string]any) (any, error) {
			*log = append(*log, name)
			if fn == nil {
				return map[string]any{"tool": name, "in": in}, nil
			}
			return fn(ctx, in)
		})
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func call(id, name, args string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}
}

// --- group 5: Agent tool registration ---

func TestWithToolsRegistration(t *testing.T) {
	var log []string
	a, b := recordingTool(t, "a", &log, nil), recordingTool(t, "b", &log, nil)

	ag := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(a), agent.WithTools(b))
	v := ag
	_, hasB := v.Tool("b")
	if ts := v.Tools(); len(ts) != 2 || ts[0].Name() != "a" || ts[1].Name() != "b" || !hasB {
		t.Fatalf("tools = %+v", ts)
	}

	dupA := recordingTool(t, "a", &log, nil)
	invalid := []struct {
		name string
		opts []agent.Option
	}{
		{"duplicate in one call", []agent.Option{agent.WithTools(a, dupA)}},
		{"duplicate across calls", []agent.Option{agent.WithTools(a), agent.WithTools(dupA)}},
		{"nil tool", []agent.Option{agent.WithTools(a, nil)}},
		{"zero tool", []agent.Option{agent.WithTools(&tool.Function{})}},
	}
	for _, tt := range invalid {
		t.Run(tt.name, func(t *testing.T) {
			opts := append([]agent.Option{agent.WithModel("m")}, tt.opts...)
			if ag, err := agent.New("x", opts...); !errors.Is(err, agent.ErrInvalid) || ag != nil {
				t.Fatalf("agent = %v, err = %v", ag, err)
			}
		})
	}
}

func TestWithToolsCopiesCallerSlice(t *testing.T) {
	var log []string
	a, b := recordingTool(t, "a", &log, nil), recordingTool(t, "b", &log, nil)
	list := []*tool.Function{a}
	ag := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(list...))
	list[0] = b
	v := ag
	_, hasA := v.Tool("a")
	_, hasB := v.Tool("b")
	if v.Tools()[0].Name() != "a" || !hasA || hasB {
		t.Fatalf("agent tools changed through caller slice: %+v", v.Tools())
	}
}

// --- group 6: model boundary ---

func TestModelRequestToolDefinitions(t *testing.T) {
	var log []string
	a := recordingTool(t, "a", &log, nil)
	w := weatherTool(t, nil)
	s := newRunState(mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(w, a)), "hi")

	req := s.modelRequest("")
	if len(req.Tools) != 2 || req.Tools[0].Name != "get_weather" || req.Tools[1].Name != "a" {
		t.Fatalf("tools = %+v", req.Tools)
	}
	if req.Tools[0].Description != "Get the weather" || string(req.Tools[0].Parameters) != weatherSchema {
		t.Fatalf("definition = %+v", req.Tools[0])
	}
	req.Tools[0].Parameters[0] = 'X'
	if w.Schema()[0] != '{' || s.modelRequest("").Tools[0].Parameters[0] != '{' {
		t.Fatal("provider mutation of Parameters reached the tool")
	}

	if got := newRunState(mustAgent(t, "y", agent.WithModel("m")), "hi").modelRequest("").Tools; got != nil {
		t.Fatalf("agent without tools sent definitions: %+v", got)
	}
}

func TestInterpretFunctionCallValidation(t *testing.T) {
	good := &items.FunctionCall{ID: "c1", Name: "t", Arguments: json.RawMessage(`{}`)}
	tests := []struct {
		name string
		out  model.Output
	}{
		{"nil call", model.Output{Kind: model.OutputFunctionCall}},
		{"empty id", model.Output{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{Name: "t", Arguments: json.RawMessage(`{}`)}}},
		{"empty name", model.Output{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c", Arguments: json.RawMessage(`{}`)}}},
		{"empty arguments", model.Output{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c", Name: "t"}}},
		{"invalid arguments", model.Output{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{`)}}},
		{"call with text", model.Output{Kind: model.OutputFunctionCall, ToolCall: good, Text: strPtr("x")}},
		{"call with payload", model.Output{Kind: model.OutputFunctionCall, ToolCall: good, Payload: json.RawMessage(`{}`)}},
		{"text with call", model.Output{Kind: model.OutputText, Text: strPtr("x"), ToolCall: good}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := model.Interpret(model.Response{Output: []model.Output{tt.out}})
			if !errors.Is(err, model.ErrInvalidResponse) {
				t.Fatalf("err = %v, want ErrInvalidModelResponse", err)
			}
		})
	}
}

func TestInterpretClassification(t *testing.T) {
	fc := func(id string) model.Output {
		return model.Output{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: id, Name: "t", Arguments: json.RawMessage(`{"a":1}`)}}
	}
	text := func(s string) model.Output { return model.Output{Kind: model.OutputText, Text: &s} }

	turn, err := model.Interpret(model.Response{Output: []model.Output{text("final")}})
	if err != nil || turn.Final != "final" || turn.Calls != nil || len(turn.Items) != 1 || turn.Items[0].Kind != items.ItemAssistant {
		t.Fatalf("text-only: %+v, %v", turn, err)
	}

	turn, err = model.Interpret(model.Response{Output: []model.Output{fc("1"), fc("2")}})
	if err != nil || len(turn.Calls) != 2 || turn.Calls[0].ID != "1" || turn.Calls[1].ID != "2" {
		t.Fatalf("calls-only: %+v, %v", turn, err)
	}

	// Mixed: text is history, not final; original order kept.
	turn, err = model.Interpret(model.Response{Output: []model.Output{text("thinking"), fc("1"), text("more")}})
	if err != nil || len(turn.Calls) != 1 || len(turn.Items) != 3 {
		t.Fatalf("mixed: %+v, %v", turn, err)
	}
	kinds := [3]items.Kind{turn.Items[0].Kind, turn.Items[1].Kind, turn.Items[2].Kind}
	if kinds != [3]items.Kind{items.ItemAssistant, items.ItemToolCall, items.ItemAssistant} || turn.Items[0].Text != "thinking" {
		t.Fatalf("mixed order = %v", kinds)
	}

	// Calls plus an unknown kind: still unsupported, nothing accepted.
	if _, err := model.Interpret(model.Response{Output: []model.Output{fc("1"), {Kind: "handoff"}}}); !errors.Is(err, model.ErrUnsupportedAction) {
		t.Fatalf("calls + handoff: err = %v", err)
	}
}

func TestInterpretClonesArguments(t *testing.T) {
	args := json.RawMessage(`{"a":1}`)
	resp := model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c", Name: "t", Arguments: args}}}}
	turn, err := model.Interpret(resp)
	if err != nil {
		t.Fatal(err)
	}
	args[1] = 'X'
	if string(turn.Calls[0].Arguments) != `{"a":1}` || string(turn.Items[0].ToolCall.Arguments) != `{"a":1}` {
		t.Fatal("accepted call aliases provider-owned bytes")
	}
}

// --- group 7: items ---

func TestValidateToolItems(t *testing.T) {
	c := &items.FunctionCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{}`)}
	r := &items.FunctionResult{CallID: "c", Output: "1"}
	tests := []struct {
		it items.Item
		ok bool
	}{
		{items.Item{Kind: items.ItemUser, Text: "x"}, true},
		{items.Item{Kind: items.ItemAssistant}, true},
		{items.Item{Kind: items.ItemUser, ToolCall: c}, false},
		{items.Item{Kind: items.ItemAssistant, ToolResult: r}, false},
		{items.Item{Kind: items.ItemToolCall, ToolCall: c}, true},
		{items.Item{Kind: items.ItemToolCall}, false},
		{items.Item{Kind: items.ItemToolCall, ToolCall: c, Text: "x"}, false},
		{items.Item{Kind: items.ItemToolCall, ToolCall: c, ToolResult: r}, false},
		{items.Item{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{Name: "t"}}, false},
		{items.Item{Kind: items.ItemToolResult, ToolResult: r}, true},
		{items.Item{Kind: items.ItemToolResult}, false},
		{items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{}}, false},
		{items.Item{Kind: items.ItemToolResult, ToolResult: r, ToolCall: c}, false},
	}
	for i, tt := range tests {
		err := validateItem(tt.it)
		if tt.ok != (err == nil) {
			t.Errorf("case %d (%s): err = %v, want ok=%v", i, tt.it.Kind, err, tt.ok)
		}
	}
}

func TestResultMustReferenceAcceptedCall(t *testing.T) {
	s := newRunState(mustAgent(t, "a", agent.WithModel("m")), "hi")
	res := items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c", Output: "1"}}
	if err := s.appendItem(res); !errors.Is(err, ErrInvalidStep) {
		t.Fatalf("result for unknown call accepted: %v", err)
	}
	s.acceptCall(call("c", "t", `{}`))
	if err := s.appendItem(res); err != nil {
		t.Fatal(err)
	}
	if err := s.appendItem(res); !errors.Is(err, ErrInvalidStep) {
		t.Fatalf("second result for one call accepted: %v", err)
	}
}

func TestSnapshotDeepCopiesToolItems(t *testing.T) {
	s := newRunState(mustAgent(t, "a", agent.WithModel("m")), "hi")
	c := call("c", "t", `{"a":1}`)
	s.acceptCall(c)
	_ = s.appendItem(items.Item{Kind: items.ItemToolCall, ToolCall: &c})
	_ = s.appendItem(items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c", Output: "1"}})

	req := s.modelRequest("")
	req.Items[1].ToolCall.Name = "evil"
	req.Items[1].ToolCall.Arguments[1] = 'X'
	req.Items[2].ToolResult.Output = "evil"
	if s.items[1].ToolCall.Name != "t" || string(s.items[1].ToolCall.Arguments) != `{"a":1}` || s.items[2].ToolResult.Output != "1" {
		t.Fatalf("provider mutation reached run state: %+v %+v", s.items[1].ToolCall, s.items[2].ToolResult)
	}
}

// --- group 8: invocation registry ---

func TestInvocationRegistry(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	s1, s2 := newRunState(ag, "x"), newRunState(ag, "y")
	if s1.invocations != nil {
		t.Fatal("registry not empty at start")
	}
	c := call("c1", "t", `{"a":1}`)
	if err := s1.checkCall(c); err != nil {
		t.Fatal(err)
	}
	s1.acceptCall(c)

	if err := s1.checkCall(c); !errors.Is(err, ErrDuplicateToolCall) || !strings.Contains(err.Error(), "already used") {
		t.Errorf("identical reuse: %v", err)
	}
	if err := s1.checkCall(call("c1", "other", `{"a":1}`)); !errors.Is(err, ErrDuplicateToolCall) || !strings.Contains(err.Error(), "different") {
		t.Errorf("conflicting name: %v", err)
	}
	if err := s1.checkCall(call("c1", "t", `{"a":2}`)); !errors.Is(err, ErrDuplicateToolCall) {
		t.Errorf("conflicting args: %v", err)
	}
	if err := s1.checkCall(call("", "t", `{}`)); !errors.Is(err, model.ErrInvalidResponse) {
		t.Errorf("empty id: %v", err)
	}
	if err := s2.checkCall(c); err != nil {
		t.Errorf("call IDs leaked across runs: %v", err)
	}
}

// --- group 9: executor ---

func newExec(policy ToolErrorAction, tools ...*tool.Function) (toolExecutor, *runState) {
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(tools...))
	if err != nil {
		panic(err)
	}
	s := newRootRunState(ag, "hi", RunConfig{MaxTurns: 1, MaxToolCalls: math.MaxInt, MaxAgentToolDepth: 1})
	return toolExecutor{agent: ag, policy: ToolErrorPolicy{Execution: policy}}, s
}

// execute runs prepared calls with executeEach and collects their results.
func (e toolExecutor) execute(ctx context.Context, prepared []preparedCall, state *runState) ([]items.FunctionResult, error) {
	var results []items.FunctionResult
	err := e.executeEach(ctx, prepared, state, func(r items.FunctionResult) error {
		results = append(results, r)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return results, nil
}

func TestPrepareRejectsWholeBatch(t *testing.T) {
	var log []string
	a := recordingTool(t, "a", &log, nil)
	w := weatherTool(t, nil)
	tooMany := make([]items.FunctionCall, maxToolCallsPerResponse+1)
	for i := range tooMany {
		tooMany[i] = call(fmt.Sprint(i), "a", `{}`)
	}
	tests := []struct {
		name  string
		calls []items.FunctionCall
		want  error
	}{
		{"unknown tool", []items.FunctionCall{call("1", "a", `{}`), call("2", "nope", `{}`)}, ErrToolNotFound},
		{"bad args later in batch", []items.FunctionCall{call("1", "a", `{}`), call("2", "get_weather", `{}`)}, tool.ErrArguments},
		{"duplicate id in batch", []items.FunctionCall{call("1", "a", `{}`), call("1", "a", `{}`)}, ErrDuplicateToolCall},
		{"empty id", []items.FunctionCall{call("1", "a", `{}`), call("", "a", `{}`)}, model.ErrInvalidResponse},
		{"too many calls", tooMany, tool.ErrLimitExceeded},
		{"empty batch", nil, ErrInvalidStep},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, s := newExec(AbortExecution, a, w)
			p, err := e.prepareBatch(tt.calls, s, nil)
			if !errors.Is(err, tt.want) || p != nil {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
			if len(s.invocations) != 0 {
				t.Fatalf("failed batch registered calls: %v", s.invocations)
			}
		})
	}
	if len(log) != 0 {
		t.Fatalf("handlers ran during preparation: %v", log)
	}
}

func TestPrepareFillsArgumentsErrorIdentity(t *testing.T) {
	e, s := newExec(AbortExecution, weatherTool(t, nil))
	_, err := e.prepareBatch([]items.FunctionCall{call("call-9", "get_weather", `{"city":1}`)}, s, nil)
	var ae *tool.ArgumentsError
	if !errors.As(err, &ae) || ae.CallID != "call-9" || ae.Tool != "get_weather" || ae.Reason != tool.ArgumentsSchemaViolation {
		t.Fatalf("err = %#v", err)
	}
}

func TestExecuteOrderAndCorrelation(t *testing.T) {
	var log []string
	a, b := recordingTool(t, "a", &log, nil), recordingTool(t, "b", &log, nil)
	e, s := newExec(AbortExecution, a, b)
	p, err := e.prepareBatch([]items.FunctionCall{call("x", "b", `{"n":1}`), call("y", "a", `{"n":2}`), call("z", "b", `{"n":3}`)}, s, nil)
	if err != nil {
		t.Fatal(err)
	}
	results, err := e.execute(context.Background(), p, s)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(log, ",") != "b,a,b" {
		t.Fatalf("execution order = %v", log)
	}
	want := []items.FunctionResult{
		{CallID: "x", Output: `{"in":{"n":1},"tool":"b"}`},
		{CallID: "y", Output: `{"in":{"n":2},"tool":"a"}`},
		{CallID: "z", Output: `{"in":{"n":3},"tool":"b"}`},
	}
	for i := range want {
		if results[i] != want[i] {
			t.Errorf("result %d = %+v, want %+v", i, results[i], want[i])
		}
	}
}

func TestExecuteCancellation(t *testing.T) {
	var log []string
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	first := recordingTool(t, "first", &log, func(context.Context, map[string]any) (any, error) {
		cancel()
		return 1, nil // succeeds, but cancellation must still win
	})
	second := recordingTool(t, "second", &log, nil)

	e, s := newExec(ReturnErrorToModel, first, second)
	p, _ := e.prepareBatch([]items.FunctionCall{call("1", "first", `{}`), call("2", "second", `{}`)}, s, nil)
	if res, err := e.execute(ctx, p, s); !errors.Is(err, context.Canceled) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if strings.Join(log, ",") != "first" {
		t.Fatalf("handler ran after cancellation: %v", log)
	}

	log = nil
	e, s = newExec(AbortExecution, second)
	p, _ = e.prepareBatch([]items.FunctionCall{call("1", "second", `{}`)}, s, nil)
	done, cancel2 := context.WithCancel(context.Background())
	cancel2()
	if _, err := e.execute(done, p, s); !errors.Is(err, context.Canceled) || len(log) != 0 {
		t.Fatalf("pre-cancelled: err = %v, ran = %v", err, log)
	}
}

func TestExecuteFailurePolicies(t *testing.T) {
	const secret = "SECRET-DB-PASSWORD"
	cause := &providerError{Code: 500}
	var log []string
	failing := recordingTool(t, "failing", &log, func(context.Context, map[string]any) (any, error) {
		return nil, fmt.Errorf("%s: %w", secret, cause)
	})
	ok := recordingTool(t, "ok", &log, nil)
	calls := []items.FunctionCall{call("1", "failing", `{}`), call("2", "ok", `{}`)}

	e, s := newExec(AbortExecution, failing, ok)
	p, _ := e.prepareBatch(calls, s, nil)
	_, err := e.execute(context.Background(), p, s)
	var pe *providerError
	if !errors.Is(err, tool.ErrExecution) || !errors.As(err, &pe) || pe.Code != 500 {
		t.Fatalf("abort: err = %v", err)
	}
	if strings.Join(log, ",") != "failing" {
		t.Fatalf("abort continued the batch: %v", log)
	}

	log = nil
	e, s = newExec(ReturnErrorToModel, failing, ok)
	p, _ = e.prepareBatch(calls, s, nil)
	results, err := e.execute(context.Background(), p, s)
	if err != nil || len(results) != 2 || strings.Join(log, ",") != "failing,ok" {
		t.Fatalf("as-result: results = %+v, err = %v, ran = %v", results, err, log)
	}
	if !results[0].IsError || results[0].CallID != "1" || results[0].Output != toolErrorOutput || strings.Contains(results[0].Output, secret) {
		t.Fatalf("as-result error result = %+v", results[0])
	}
	if results[1].IsError {
		t.Fatalf("second result marked as error: %+v", results[1])
	}
}

func TestExecuteFatalOutputErrorsIgnorePolicy(t *testing.T) {
	ch, _ := tool.FunctionOf("ch", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (chan int, error) { return nil, nil })
	e, s := newExec(ReturnErrorToModel, ch)
	p, _ := e.prepareBatch([]items.FunctionCall{call("1", "ch", `{}`)}, s, nil)
	if _, err := e.execute(context.Background(), p, s); !errors.Is(err, tool.ErrResult) {
		t.Fatalf("err = %v, want ErrToolResult even under AsResult", err)
	}
}

func TestExecuteNoRetryNoGoroutines(t *testing.T) {
	runs := 0
	var stacks string
	fnTool, _ := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (int, error) {
			runs++
			buf := make([]byte, 1<<20)
			stacks = string(buf[:runtime.Stack(buf, true)])
			return 0, errors.New("fail")
		})
	for _, policy := range []ToolErrorAction{AbortExecution, ReturnErrorToModel} {
		runs = 0
		e, s := newExec(policy, fnTool)
		p, _ := e.prepareBatch([]items.FunctionCall{call("1", "t", `{}`)}, s, nil)
		_, _ = e.execute(context.Background(), p, s)
		if runs != 1 {
			t.Fatalf("policy %d: handler ran %d times", policy, runs)
		}
		faketest.AssertNoSDKGoroutines(t, stacks)
	}
}

// --- review fixes ---

func TestCheckCallComparesJSONSemantically(t *testing.T) {
	s := newRunState(mustAgent(t, "a", agent.WithModel("m")), "hi")
	s.acceptCall(call("c1", "t", `{"a":1,"b":[true]}`))
	if err := s.checkCall(call("c1", "t", ` { "b" : [ true ], "a" : 1 } `)); !errors.Is(err, ErrDuplicateToolCall) || !strings.Contains(err.Error(), "already used") {
		t.Errorf("equivalent repeat: %v", err)
	}
	if err := s.checkCall(call("c1", "t", `{"a":1.0,"b":[true]}`)); !errors.Is(err, ErrDuplicateToolCall) || !strings.Contains(err.Error(), "different") {
		t.Errorf("different number literal: %v", err)
	}
}

func TestRunHandlerPanicFollowsPolicy(t *testing.T) {
	fnTool, _ := tool.FunctionOf("p", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (int, error) { panic("nil map") })
	resp := faketest.CallsResponse(call("1", "p", `{}`))

	fake := faketest.New(faketest.Response{Response: resp})
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, fnTool), items.UserMessage("hi"))
	if !errors.Is(err, tool.ErrExecution) {
		t.Fatalf("abort: err = %v", err)
	}

	fake = faketest.New(faketest.Response{Response: resp}, faketest.Response{Response: faketest.TextResponse("recovered")})
	res, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), toolAgent(t, fnTool), items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "recovered" {
		t.Fatalf("as-result: res = %v, err = %v", res, err)
	}
}

func TestToolErrorsHaveSinglePrefix(t *testing.T) {
	ch, _ := tool.FunctionOf("ch", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (chan int, error) { return nil, nil })
	fnTool, _ := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler)
	big := `{"a":"` + strings.Repeat("x", tool.MaxArgumentsBytes) + `"}`
	cases := []model.Response{
		faketest.CallsResponse(call("1", "ch", `{}`)),
		faketest.CallsResponse(call("1", "t", big)),
		faketest.CallsResponse(call("1", "nope", `{}`)),
	}
	for i, resp := range cases {
		fake := faketest.New(faketest.Response{Response: resp})
		_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, ch, fnTool), items.UserMessage("hi"))
		if err == nil || strings.Count(err.Error(), "agents:") != 1 {
			t.Errorf("case %d: %v", i, err)
		}
	}
}
