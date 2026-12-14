package runner

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

const validWeather = `{"city":"Oslo","temp_c":3.5}`

// structuredAgent returns an Agent named name with the weather output type.
func structuredAgent(t *testing.T, name string, opts ...agent.Option) *agent.Agent {
	t.Helper()
	return mustAgent(t, name, append([]agent.Option{agent.WithModel("m-" + name), agent.WithOutputType(mustWeatherOut(t))}, opts...)...)
}

func wantFinalOutputError(t *testing.T, err error, reason output.Reason, ag runinfo.AgentID) {
	t.Helper()
	var fe *output.Error
	if !errors.As(err, &fe) || fe.Reason != reason || fe.AgentID != ag {
		t.Fatalf("want *output.Error(%v, %s), got %v", reason, ag, err)
	}
	if !errors.Is(err, output.ErrInvalidFinal) || !errors.Is(err, model.ErrInvalidResponse) {
		t.Fatalf("sentinels not matched: %v", err)
	}
}

// --- 3.1 Agent registration ---

func TestWithOutputTypeRegistration(t *testing.T) {
	ot := mustWeatherOut(t)
	a := mustAgent(t, "s", agent.WithModel("m"), agent.WithOutputType(ot))
	if a.OutputType() == nil || a.OutputType().Name() != ot.Name() {
		t.Fatal("output.Type accessor")
	}
	if mustAgent(t, "t", agent.WithModel("m")).OutputType() != nil {
		t.Fatal("text agent has an output type")
	}
	for name, opt := range map[string][]agent.Option{
		"nil":        {agent.WithOutputType(nil)},
		"zero value": {agent.WithOutputType(&output.Type{})},
		"twice":      {agent.WithOutputType(ot), agent.WithOutputType(ot)},
	} {
		if _, err := agent.New("x", append([]agent.Option{agent.WithModel("m")}, opt...)...); !errors.Is(err, agent.ErrInvalid) {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
	// Mixed graphs need no conversion.
	b := structuredAgent(t, "B")
	fnTool := mustAgentTool(t, structuredAgent(t, "C"))
	mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithAgentTools(fnTool))
}

// --- 3.2 model requests ---

func TestStructuredRequestCarriesSchema(t *testing.T) {
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse(validWeather)),
	)
	a := structuredAgent(t, "A", agent.WithTools(mustTool(t, "noop")))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	for i, req := range fake.Requests() {
		o := req.Output
		if o == nil || o.Name != "final_output" || !o.Strict || string(o.Schema) != weatherOutSchema {
			t.Fatalf("request %d output = %+v", i, o)
		}
	}
}

func TestTextRequestUnchanged(t *testing.T) {
	fake := faketest.New(resp(faketest.TextResponse("hi")))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructions("i"))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	want := model.Request{Model: "m", Instructions: "i", Items: []items.Item{{Kind: items.ItemUser, Text: "q"}}}
	if got := fake.Requests()[0]; !reflect.DeepEqual(got, want) {
		t.Fatalf("request = %+v", got)
	}
}

func TestProviderMutatingSchemaIsIsolated(t *testing.T) {
	ot := mustWeatherOut(t)
	n := 0
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		n++
		if string(req.Output.Schema) != weatherOutSchema {
			t.Errorf("request %d saw mutated schema", n)
		}
		req.Output.Schema[0] = 'X'
		req.Output.Name = "changed"
		if n == 1 {
			return faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)}), nil
		}
		return faketest.TextResponse(validWeather), nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(ot), agent.WithTools(mustTool(t, "noop")))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	if string(ot.Schema()) != weatherOutSchema || ot.Name() != "final_output" {
		t.Fatal("output type changed by provider")
	}
}

// --- 3.3 execution ---

func TestStructuredRunSuccess(t *testing.T) {
	raw := " {\n  \"city\": \"Oslo\", \"temp_c\": 3.5 }\n"
	fake := faketest.New(resp(faketest.TextResponse(raw)))
	a := structuredAgent(t, "A")
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != raw {
		t.Fatalf("FinalOutput = %q", res.FinalOutput)
	}
	w, err := agent.FinalOutputAs[forecast](res)
	if err != nil || w.City != "Oslo" || w.TempC != 3.5 {
		t.Fatalf("value = %+v, %v", w, err)
	}
	if res.Turns != 1 || res.RootTurns != 1 || res.LastAgent != a || res.AgentID != a.ID() {
		t.Fatalf("result = %+v", res)
	}
}

func TestTextRunValueIsText(t *testing.T) {
	fake := faketest.New(resp(faketest.TextResponse("")))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := res.FinalOutputValue.(string); !ok || v != "" {
		t.Fatalf("value = %#v", res.FinalOutputValue)
	}
}

func TestStructuredRunRejectsInvalidAnswerOnce(t *testing.T) {
	var lastItems []items.Item
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		lastItems = req.Items
		return faketest.TextResponse(`{"city":"Oslo"}`), nil
	})
	a := structuredAgent(t, "A")
	res, err := mustRunner(t, WithProvider(fake), WithMaxTurns(5)).Run(context.Background(), a, items.UserMessage("q"))
	if res != nil {
		t.Fatal("result returned with error")
	}
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, a.ID())
	if fake.Calls() != 1 {
		t.Fatalf("provider calls = %d", fake.Calls())
	}
	if kinds(lastItems) != "u:q" {
		t.Fatalf("history = %s", kinds(lastItems))
	}
}

func TestStructuredInvalidAnswerOnLastTurn(t *testing.T) {
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse("not json")),
	)
	a := structuredAgent(t, "A", agent.WithTools(mustTool(t, "noop")))
	_, err := mustRunner(t, WithProvider(fake), WithMaxTurns(2)).Run(context.Background(), a, items.UserMessage("q"))
	wantFinalOutputError(t, err, output.ReasonInvalidJSON, a.ID())
	if errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatal("reported as a turn limit")
	}
}

func TestStructuredIntermediateTextNotValidated(t *testing.T) {
	note := "let me check the weather"
	call := items.FunctionCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)}
	fake := faketest.New(
		resp(model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &note}, {Kind: model.OutputFunctionCall, ToolCall: &call}}}),
		resp(faketest.TextResponse(validWeather)),
	)
	a := structuredAgent(t, "A", agent.WithTools(mustTool(t, "noop")))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(fake.Requests()[1].Items); got != "u:q a:"+note+" c:1 r:1" {
		t.Fatalf("history = %s", got)
	}
	if res.Turns != 2 {
		t.Fatalf("turns = %d", res.Turns)
	}
}

func TestStructuralErrorPrecedesValidation(t *testing.T) {
	a, b := validWeather, validWeather
	fake := faketest.New(resp(model.Response{Output: []model.Output{
		{Kind: model.OutputText, Text: &a}, {Kind: model.OutputText, Text: &b},
	}}))
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), structuredAgent(t, "A"), items.UserMessage("q"))
	if !errors.Is(err, model.ErrInvalidResponse) || errors.Is(err, output.ErrInvalidFinal) {
		t.Fatalf("err = %v", err)
	}
}

func TestCancellationPrecedesValidation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		cancel()
		return faketest.TextResponse("not json"), nil
	})
	_, err := mustRunner(t, WithProvider(fake)).Run(ctx, structuredAgent(t, "A"), items.UserMessage("q"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, output.ErrInvalidFinal) {
		t.Fatalf("err = %v", err)
	}
}

func TestControlledStructuredCompletionNeedsValue(t *testing.T) {
	r := mustRunner(t, WithProvider(faketest.New()))
	step, _ := scriptedSteps(stepResult{kind: stepCompleted, output: validWeather})
	_, err := r.runLoop(context.Background(), r.newRootState(structuredAgent(t, "A"), "q"), step, noTools)
	if !errors.Is(err, ErrInvalidStep) {
		t.Fatalf("err = %v", err)
	}
}

func TestStructuredTurnsMatchText(t *testing.T) {
	call := func(id string) faketest.Response {
		return resp(faketest.CallsResponse(items.FunctionCall{ID: id, Name: "noop", Arguments: json.RawMessage(`{}`)}))
	}
	run := func(a *agent.Agent) *agent.Result {
		fake := faketest.New(call("1"), call("2"), resp(faketest.TextResponse(validWeather)))
		res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	s := run(structuredAgent(t, "A", agent.WithTools(mustTool(t, "noop"))))
	x := run(mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop"))))
	if s.Turns != 3 || s.Turns != x.Turns || s.RootTurns != x.RootTurns || s.FinalOutput != x.FinalOutput {
		t.Fatalf("structured %+v vs text %+v", s, x)
	}
}

func TestStructuredValuesDoNotAlias(t *testing.T) {
	ot, err := output.TypeOf[*forecast](json.RawMessage(weatherOutSchema))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(ot))
	text := `{"city":"Oslo","temp_c":1,"tags":{"k":"v"}}`
	fake := faketest.New(resp(faketest.TextResponse(text)), resp(faketest.TextResponse(text)))
	r := mustRunner(t, WithProvider(fake))
	r1, err1 := r.Run(context.Background(), a, items.UserMessage("q"))
	r2, err2 := r.Run(context.Background(), a, items.UserMessage("q"))
	if err1 != nil || err2 != nil {
		t.Fatal(err1, err2)
	}
	w1, _ := agent.FinalOutputAs[*forecast](r1)
	w2, _ := agent.FinalOutputAs[*forecast](r2)
	w1.Tags["k"] = "changed"
	if w1 == w2 || w2.Tags["k"] != "v" {
		t.Fatal("decoded values alias")
	}
}

func TestStructuredRunStartsNoGoroutines(t *testing.T) {
	var stacks string
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return faketest.TextResponse(validWeather), nil
	})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), structuredAgent(t, "A"), items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
}

// --- 3.4 handoffs ---

func TestHandoffTextToStructuredOutput(t *testing.T) {
	b := structuredAgent(t, "B")
	a := mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(b)))
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_b", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse(validWeather)),
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if reqs[0].Output != nil || reqs[1].Output == nil || reqs[1].Model != "m-B" {
		t.Fatalf("outputs = %+v / %+v", reqs[0].Output, reqs[1].Output)
	}
	if w, err := agent.FinalOutputAs[forecast](res); err != nil || w.City != "Oslo" || res.LastAgent != b {
		t.Fatalf("result = %+v, %v", res, err)
	}
}

func TestHandoffStructuredToTextOutput(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m-B"))
	a := structuredAgent(t, "A", agent.WithHandoffs(agent.HandoffTo(b)))
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_b", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse("plain words")),
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if fake.Requests()[1].Output != nil || res.FinalOutputValue != "plain words" || res.LastAgent != b {
		t.Fatalf("result = %+v", res)
	}
}

func TestHandoffInvalidOutputIdentifiesDestination(t *testing.T) {
	b := structuredAgent(t, "B")
	a := mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(b)))
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_b", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse(`{"city":1}`)),
	)
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, b.ID())
}

// --- 4. AgentTools ---

func agentToolCall(id, input string) faketest.Response {
	args, _ := json.Marshal(map[string]string{"input": input})
	return resp(faketest.CallsResponse(items.FunctionCall{ID: id, Name: "c", Arguments: args}))
}

func lastToolResult(t *testing.T, req model.Request) items.FunctionResult {
	t.Helper()
	it := req.Items[len(req.Items)-1]
	if it.Kind != items.ItemToolResult {
		t.Fatalf("last item kind = %v", it.Kind)
	}
	return *it.ToolResult
}

func TestAgentToolStructuredResultIsObject(t *testing.T) {
	child := structuredAgent(t, "C")
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := faketest.New(
		agentToolCall("1", "weather?"),
		resp(faketest.TextResponse("{ \"city\" : \"Oslo\",\n \"temp_c\": 3.5 }")),
		resp(faketest.TextResponse("done")),
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if reqs[0].Output != nil || reqs[1].Output == nil {
		t.Fatal("caller and child request outputs")
	}
	r := lastToolResult(t, reqs[2])
	if r.CallID != "1" || r.IsError || r.Output != validWeather {
		t.Fatalf("tool result = %+v", r)
	}
	if res.FinalOutputValue != "done" {
		t.Fatalf("parent value = %#v", res.FinalOutputValue)
	}
}

func TestAgentToolTextResultUnchanged(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("m-C"))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse(validWeather)), resp(faketest.TextResponse("done")))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	want, _ := json.Marshal(validWeather)
	if r := lastToolResult(t, fake.Requests()[2]); r.Output != string(want) {
		t.Fatalf("tool result = %s", r.Output)
	}
}

func TestAgentToolHandoffToStructuredInside(t *testing.T) {
	d := structuredAgent(t, "D")
	child := mustAgent(t, "C", agent.WithModel("m-C"), agent.WithHandoffs(agent.HandoffTo(d)))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := faketest.New(
		agentToolCall("1", "x"),
		resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_d", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse(validWeather)),
		resp(faketest.TextResponse("done")),
	)
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	if r := lastToolResult(t, fake.Requests()[3]); r.Output != validWeather {
		t.Fatalf("tool result = %s", r.Output)
	}
}

func TestAgentToolStructuredOutputTooLarge(t *testing.T) {
	ot, err := output.TypeOf[map[string]any](json.RawMessage(`{"type":"object"}`))
	if err != nil {
		t.Fatal(err)
	}
	child := mustAgent(t, "C", agent.WithModel("m"), agent.WithOutputType(ot))
	parent := mustAgent(t, "P", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, child)))
	big := `{"x":"` + strings.Repeat("a", tool.MaxOutputBytes) + `"}`
	for _, policy := range []ToolErrorAction{AbortExecution, ReturnErrorToModel} {
		fake := faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse(big)), resp(faketest.TextResponse("done")))
		_, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy})).Run(context.Background(), parent, items.UserMessage("q"))
		if !errors.Is(err, tool.ErrLimitExceeded) {
			t.Fatalf("policy %d: err = %v", policy, err)
		}
	}
}

func TestAgentToolInvalidStructuredAnswer(t *testing.T) {
	child := structuredAgent(t, "C")
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))

	fake := faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse(`SECRET`)))
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("q"))
	var fe *output.Error
	if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, output.ErrInvalidFinal) || !errors.As(err, &fe) || fe.AgentID != child.ID() {
		t.Fatalf("abort: err = %v", err)
	}

	fake = faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse(`SECRET`)), resp(faketest.TextResponse("recovered")))
	res, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), parent, items.UserMessage("q"))
	if err != nil || res.FinalOutput != "recovered" {
		t.Fatalf("as result: %v %v", res, err)
	}
	r := lastToolResult(t, fake.Requests()[2])
	if !r.IsError || r.CallID != "1" || strings.Contains(r.Output, "SECRET") || strings.Contains(r.Output, "schema") {
		t.Fatalf("tool result = %+v", r)
	}
}

func TestStructuredCallerWithTextTarget(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("m-C"))
	parent := structuredAgent(t, "P", agent.WithAgentTools(mustAgentTool(t, child)))
	fake := faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse("not json at all")), resp(faketest.TextResponse(validWeather)))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if fake.Requests()[1].Output != nil {
		t.Fatal("text child received the caller's schema")
	}
	if _, err := agent.FinalOutputAs[forecast](res); err != nil {
		t.Fatal(err)
	}
}

// --- 5.1 streaming ---

func TestStreamStructuredOutput(t *testing.T) {
	script := func() *faketest.StreamingProvider {
		return faketest.NewStreaming(faketest.Stream{
			Deltas:   faketest.TextDeltas(`{"city":"Os`, `lo","temp_c":3.5}`),
			Response: faketest.TextResponse(validWeather),
		})
	}
	a := structuredAgent(t, "A")
	st := mustStream(t, mustRunner(t, WithProvider(script())), a, "q")
	evs := collect(st)
	assertOrder(t, evs, "agent:A", `raw:{"city":"Os`, `raw:lo","temp_c":3.5}`,
		"item:message_output_created:"+validWeather, "finished:"+validWeather)
	fin := evs[len(evs)-1].(RunFinishedEvent)
	res, err := st.Result()
	if err != nil || fin.Result != res {
		t.Fatalf("result mismatch: %v", err)
	}
	plain, err := mustRunner(t, WithProvider(script())).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(res.FinalOutputValue, plain.FinalOutputValue) || res.FinalOutput != plain.FinalOutput {
		t.Fatalf("stream %+v vs run %+v", res, plain)
	}
}

func TestStreamStructuredOutputRejected(t *testing.T) {
	f := faketest.NewStreaming(faketest.Stream{
		Deltas:   faketest.TextDeltas(`{"city":`, `"Oslo"`),
		Response: faketest.TextResponse(`{"city":"Oslo"`),
	})
	a := structuredAgent(t, "A")
	st := mustStream(t, mustRunner(t, WithProvider(f)), a, "q")
	evs := collect(st)
	assertOrder(t, evs, "agent:A", `raw:{"city":`, `raw:"Oslo"`, "finished:error")
	fin := evs[len(evs)-1].(RunFinishedEvent)
	wantFinalOutputError(t, fin.Err, output.ReasonInvalidJSON, a.ID())
	if _, err := st.Result(); err != fin.Err {
		t.Fatalf("Result err = %v", err)
	}
}

// --- 5.2 sessions ---

func TestSessionStructuredCommit(t *testing.T) {
	raw := "{ \"city\": \"Oslo\", \"temp_c\": 3.5 }"
	sess := session.NewMemory()
	fake := faketest.New(resp(faketest.TextResponse(raw)))
	res, err := runSession(t, mustRunner(t, WithProvider(fake)), sess, structuredAgent(t, "A"), "q")
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(loadAll(t, sess).Items); got != "u:q a:"+raw {
		t.Fatalf("session = %s", got)
	}
	if _, err := agent.FinalOutputAs[forecast](res); err != nil {
		t.Fatal(err)
	}
}

func TestSessionStructuredRejectedPersistsNothing(t *testing.T) {
	script := func() []faketest.Stream {
		return []faketest.Stream{
			faketest.CallsStream(items.FunctionCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)}),
			{Response: faketest.TextResponse("nope")},
		}
	}
	a := structuredAgent(t, "A", agent.WithTools(mustTool(t, "noop")))

	sess := session.NewMemory()
	_, err := runSession(t, mustRunner(t, WithProvider(faketest.NewStreaming(script()...))), sess, a, "q")
	wantFinalOutputError(t, err, output.ReasonInvalidJSON, a.ID())
	if h := loadAll(t, sess); len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("session = %s v%d", kinds(h.Items), h.Version)
	}

	sess = session.NewMemory()
	st := mustSessionStream(t, mustRunner(t, WithProvider(faketest.NewStreaming(script()...))), sess, a, "q")
	collect(st)
	if _, err := st.Result(); !errors.Is(err, output.ErrInvalidFinal) {
		t.Fatalf("stream err = %v", err)
	}
	if h := loadAll(t, sess); len(h.Items) != 0 {
		t.Fatalf("stream session = %s", kinds(h.Items))
	}
}

func TestSessionPlainHistoryThenStructured(t *testing.T) {
	sess := session.NewMemory()
	fake := faketest.New(resp(faketest.TextResponse("plain earlier answer")), resp(faketest.TextResponse(validWeather)))
	r := mustRunner(t, WithProvider(fake))
	if _, err := runSession(t, r, sess, mustAgent(t, "T", agent.WithModel("m")), "one"); err != nil {
		t.Fatal(err)
	}
	res, err := runSession(t, r, sess, structuredAgent(t, "A"), "two")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := agent.FinalOutputAs[forecast](res); err != nil {
		t.Fatal(err)
	}
	if got := kinds(loadAll(t, sess).Items); got != "u:one a:plain earlier answer u:two a:"+validWeather {
		t.Fatalf("session = %s", got)
	}
}
