package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

func toolAgent(t *testing.T, tools ...*tool.Function) *agent.Agent {
	t.Helper()
	return mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(tools...))
}

// --- options ---

func TestWithToolErrorPolicy(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New()))
	if r.toolErrors != DefaultToolErrorPolicy() {
		t.Fatalf("default policy = %+v", r.toolErrors)
	}
	set := ToolErrorPolicy{NotFound: ReturnErrorToModel, Arguments: ReturnErrorToModel, Execution: ReturnErrorToModel, LimitExceeded: ReturnErrorToModel}
	r = mustRunner(t, WithProvider(faketest.New()), WithToolErrorPolicy(set))
	if r.toolErrors != set {
		t.Fatalf("policy = %+v", r.toolErrors)
	}
	for name, p := range map[string]ToolErrorPolicy{
		"NotFound": {NotFound: 9}, "Arguments": {Arguments: 9}, "Execution": {Execution: 9}, "LimitExceeded": {LimitExceeded: 9},
	} {
		if _, err := New(WithProvider(faketest.New()), WithToolErrorPolicy(p)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: unknown action: err = %v", name, err)
		}
	}
}

// --- single turn ---

func TestRunSingleTurnReturnsContinueForCalls(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "get_weather", `{"city":"Oslo"}`))})
	r := mustRunner(t, WithProvider(fake))
	s := r.newRootState(toolAgent(t, weatherTool(t, nil)), "hi")
	step, err := r.runSingleTurn(context.Background(), s)
	if err != nil {
		t.Fatal(err)
	}
	if step.kind != stepContinue || len(step.calls) != 1 || step.calls[0].ID != "c1" || len(step.items) != 1 {
		t.Fatalf("step = %+v", step)
	}
	if len(s.items) != 1 {
		t.Fatal("runSingleTurn recorded tool items itself")
	}
}

// --- loop ---

func TestRunToolThenFinalText(t *testing.T) {
	calls := 0
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("c1", "get_weather", `{"city":"Oslo"}`))},
		faketest.Response{Response: faketest.TextResponse("It is 4 degrees")},
	)
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(2))
	ag := toolAgent(t, weatherTool(t, &calls))

	res, err := r.Run(context.Background(), ag, items.UserMessage("weather?"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "It is 4 degrees" || res.Turns != 2 || calls != 1 {
		t.Fatalf("res = %+v, handler calls = %d", res, calls)
	}

	reqs := fake.Requests()
	if len(reqs) != 2 || len(reqs[0].Tools) != 1 || reqs[0].Tools[0].Name != "get_weather" {
		t.Fatalf("requests = %+v", reqs)
	}
	list := reqs[1].Items
	if len(list) != 3 || list[0].Kind != items.ItemUser || list[1].Kind != items.ItemToolCall || list[2].Kind != items.ItemToolResult {
		t.Fatalf("second request history = %+v", list)
	}
	if list[1].ToolCall.ID != "c1" || list[2].ToolResult.CallID != "c1" || list[2].ToolResult.Output != `{"temperature":4}` || list[2].ToolResult.IsError {
		t.Fatalf("call/result = %+v / %+v", list[1].ToolCall, list[2].ToolResult)
	}
}

func TestRunMultipleCallsAndTurns(t *testing.T) {
	var log []string
	a, b := recordingTool(t, "a", &log, nil), recordingTool(t, "b", &log, nil)
	text := "checking"
	mixed := faketest.CallsResponse(call("1", "a", `{}`), call("2", "b", `{}`))
	mixed.Output = append([]model.Output{{Kind: model.OutputText, Text: &text}}, mixed.Output...)
	fake := faketest.New(
		faketest.Response{Response: mixed},
		faketest.Response{Response: faketest.CallsResponse(call("3", "a", `{"again":true}`))},
		faketest.Response{Response: faketest.TextResponse("done")},
	)
	r := mustRunner(t, WithProvider(fake))
	res, err := r.Run(context.Background(), toolAgent(t, a, b), items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done" || res.Turns != 3 || strings.Join(log, ",") != "a,b,a" {
		t.Fatalf("res = %+v, log = %v", res, log)
	}

	final := fake.Requests()[2].Items
	var got []string
	for _, it := range final {
		switch it.Kind {
		case items.ItemToolCall:
			got = append(got, "call:"+it.ToolCall.ID)
		case items.ItemToolResult:
			got = append(got, "result:"+it.ToolResult.CallID)
		default:
			got = append(got, string(it.Kind)+":"+it.Text)
		}
	}
	want := "user:go,assistant:checking,call:1,call:2,result:1,result:2,call:3,result:3"
	if strings.Join(got, ",") != want {
		t.Fatalf("history = %s\nwant      %s", strings.Join(got, ","), want)
	}
}

func TestRunMaxTurnsWithTools(t *testing.T) {
	calls := 0
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "get_weather", `{"city":"x"}`))})
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(1))
	res, err := r.Run(context.Background(), toolAgent(t, weatherTool(t, &calls)), items.UserMessage("hi"))
	if !errors.Is(err, ErrMaxTurnsExceeded) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if calls != 1 || fake.Calls() != 1 {
		t.Fatalf("handler calls = %d, model calls = %d; want 1, 1", calls, fake.Calls())
	}

	// Budget 2 with tools requested twice: both handlers run before continuation fails.
	calls = 0
	fake = faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("c1", "get_weather", `{"city":"x"}`))},
		faketest.Response{Response: faketest.CallsResponse(call("c2", "get_weather", `{"city":"y"}`))},
	)
	r = mustRunner(t, WithProvider(fake), WithMaxTurns(2))
	if _, err := r.Run(context.Background(), toolAgent(t, weatherTool(t, &calls)), items.UserMessage("hi")); !errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("err = %v", err)
	}
	if calls != 2 || fake.Calls() != 2 {
		t.Fatalf("handler calls = %d, model calls = %d; want 2, 2", calls, fake.Calls())
	}
}

func TestRunToolFailures(t *testing.T) {
	cause := &providerError{Code: 503}
	var log []string
	failing := recordingTool(t, "failing", &log, func(context.Context, map[string]any) (any, error) {
		return nil, fmt.Errorf("internal detail: %w", cause)
	})

	tests := []struct {
		name string
		resp model.Response
		want error
	}{
		{"unknown tool", faketest.CallsResponse(call("1", "rm_rf", `{}`)), ErrToolNotFound},
		{"bad arguments", faketest.CallsResponse(call("1", "get_weather", `{"city":7}`)), tool.ErrArguments},
		{"malformed call", model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall}}}, model.ErrInvalidResponse},
		{"handler error (abort)", faketest.CallsResponse(call("1", "failing", `{}`)), tool.ErrExecution},
		{"unsupported action", model.Response{Output: []model.Output{{Kind: "hosted_tool"}}}, model.ErrUnsupportedAction},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			log = nil
			calls := 0
			fake := faketest.New(faketest.Response{Response: tt.resp}, faketest.Response{Response: faketest.TextResponse("never")})
			r := mustRunner(t, WithProvider(fake))
			res, err := r.Run(context.Background(), toolAgent(t, weatherTool(t, &calls), failing), items.UserMessage("hi"))
			if !errors.Is(err, tt.want) || res != nil {
				t.Fatalf("res = %v, err = %v; want %v", res, err, tt.want)
			}
			if calls != 0 || fake.Calls() != 1 {
				t.Fatalf("weather calls = %d, model calls = %d", calls, fake.Calls())
			}
		})
	}
	var pe *providerError
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("1", "failing", `{}`))})
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, failing), items.UserMessage("hi"))
	if !errors.As(err, &pe) || pe.Code != 503 {
		t.Fatalf("handler cause lost: %v", err)
	}
}

func TestRunToolFailureAsResult(t *testing.T) {
	var log []string
	failing := recordingTool(t, "failing", &log, func(context.Context, map[string]any) (any, error) {
		return nil, errors.New("SECRET connection string")
	})
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("1", "failing", `{}`))},
		faketest.Response{Response: faketest.TextResponse("sorry, the tool failed")},
	)
	r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	res, err := r.Run(context.Background(), toolAgent(t, failing), items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "sorry, the tool failed" || len(log) != 1 {
		t.Fatalf("res = %+v, err = %v, ran = %v", res, err, log)
	}
	result := fake.Requests()[1].Items[2].ToolResult
	if !result.IsError || result.CallID != "1" || strings.Contains(result.Output, "SECRET") {
		t.Fatalf("model-visible result = %+v", result)
	}
}

func TestRunProviderErrorAfterTools(t *testing.T) {
	want := errors.New("provider down")
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("1", "get_weather", `{"city":"x"}`))},
		faketest.Response{Err: want},
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, weatherTool(t, nil)), items.UserMessage("hi"))
	if !errors.Is(err, want) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
}

func TestRunCancelledDuringTool(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sawCancel := false
	slow, _ := tool.FunctionOf("slow", "d", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (int, error) {
			cancel()
			<-ctx.Done()
			sawCancel = true
			return 0, ctx.Err()
		})
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("1", "slow", `{}`))},
		faketest.Response{Response: faketest.TextResponse("never")},
	)
	// AsResult must not turn cancellation into a model-visible result.
	r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	res, err := r.Run(ctx, toolAgent(t, slow), items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || res != nil || !sawCancel || fake.Calls() != 1 {
		t.Fatalf("res = %v, err = %v, sawCancel = %v, model calls = %d", res, err, sawCancel, fake.Calls())
	}
}

func TestRunDuplicateCallIDAcrossTurns(t *testing.T) {
	calls := 0
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("same", "get_weather", `{"city":"x"}`))},
		faketest.Response{Response: faketest.CallsResponse(call("same", "get_weather", `{"city":"x"}`))},
	)
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, weatherTool(t, &calls)), items.UserMessage("hi"))
	if !errors.Is(err, ErrDuplicateToolCall) || calls != 1 {
		t.Fatalf("err = %v, handler calls = %d; want duplicate rejected without re-execution", err, calls)
	}
}

func TestRunTextOnlyAgentUnaffected(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("plain")})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "plain" || res.Turns != 1 {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	if fake.Requests()[0].Tools != nil {
		t.Fatal("text-only agent sent tool definitions")
	}
}

// --- concurrency ---

// toolEchoProvider asks for one tool call per input, then echoes the result.
func toolEchoProvider() *faketest.Provider {
	return faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		last := req.Items[len(req.Items)-1]
		if last.Kind == items.ItemToolResult {
			return faketest.TextResponse(req.Items[0].Text + "=" + last.ToolResult.Output), nil
		}
		in := req.Items[0].Text
		args, _ := json.Marshal(map[string]string{"city": in})
		return faketest.CallsResponse(items.FunctionCall{ID: "call-" + in, Name: "get_weather", Arguments: args}), nil
	})
}

func TestRunConcurrentToolRuns(t *testing.T) {
	fake := toolEchoProvider()
	r := mustRunner(t, WithProvider(fake))
	ag := toolAgent(t, weatherTool(t, nil))

	const n = 48
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in := strings.Repeat("x", i%7+1) + fmt.Sprint(i)
			res, err := r.Run(context.Background(), ag, items.UserMessage(in))
			if err != nil {
				t.Errorf("run %d: %v", i, err)
				return
			}
			want := fmt.Sprintf("%s={\"temperature\":%d}", in, len(in))
			if res.FinalOutput != want || res.Turns != 2 {
				t.Errorf("run %d: %+v, want %q", i, res, want)
			}
		}()
	}
	wg.Wait()

	// Every follow-up request carries only its own run's call and result.
	for _, req := range fake.Requests() {
		if len(req.Items) == 1 {
			continue
		}
		in := req.Items[0].Text
		if len(req.Items) != 3 || req.Items[1].ToolCall.ID != "call-"+in || req.Items[2].ToolResult.CallID != "call-"+in {
			t.Fatalf("history mixed across runs: %+v", req.Items)
		}
	}
}
