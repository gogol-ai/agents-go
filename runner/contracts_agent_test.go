package runner

// Tests of the documented contracts (ownership, zero values and nil,
// errors, concurrency) of the Agent, Handoff, AgentTool, guardrail, output
// type, and tool-use configuration API.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/gogol-ai/agents-go/tool"
)

func contractRunner(t *testing.T, fn func(context.Context, model.Request) (model.Response, error), opts ...Option) *Runner {
	t.Helper()
	return mustRunner(t, append([]Option{WithProvider(faketest.NewFunc(fn))}, opts...)...)
}

func textFn(text string) func(context.Context, model.Request) (model.Response, error) {
	return func(context.Context, model.Request) (model.Response, error) {
		return faketest.TextResponse(text), nil
	}
}

func callResp(id, name, args string) model.Response {
	return faketest.ResponseOf(faketest.CallOutput("o"+id, items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}))
}

// --- ownership: copy in and copy out ---

func TestContractHostedToolsAreDeepCopied(t *testing.T) {
	cfg := json.RawMessage(`{"k":"v"}`)
	in := []model.HostedTool{{Provider: "p", Type: "t", Config: cfg}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHostedTools(in...))
	cfg[2] = 'X'
	in[0].Type = "changed"
	got := a.HostedTools()
	if got[0].Type != "t" || string(got[0].Config) != `{"k":"v"}` {
		t.Fatalf("agent shares storage with the caller's hosted tools: %+v", got[0])
	}
	got[0].Config[2] = 'Y'
	got[0].Type = "changed"
	if again := a.HostedTools(); again[0].Type != "t" || string(again[0].Config) != `{"k":"v"}` {
		t.Fatalf("HostedTools returned storage shared with the agent: %+v", again[0])
	}
}

func TestContractModelSettingsAreDeepCopied(t *testing.T) {
	temp := 0.5
	extra := map[string]json.RawMessage{"k": json.RawMessage(`"v"`)}
	hdr := map[string]string{"h": "1"}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{
		Temperature: &temp, Extra: extra, ExtraHeaders: hdr,
	}))
	temp = 0.9
	extra["k"][1] = 'X'
	extra["new"] = json.RawMessage(`1`)
	hdr["h"] = "2"

	var mu sync.Mutex
	var seen []model.Settings
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		mu.Lock()
		seen = append(seen, req.Settings)
		mu.Unlock()
		// A provider that scribbles over its request must not change the
		// Agent's settings.
		*req.Settings.Temperature = 0.1
		req.Settings.Extra["k"][1] = 'Z'
		req.Settings.ExtraHeaders["h"] = "3"
		return faketest.TextResponse("ok"), nil
	})
	for range 2 {
		if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
			t.Fatal(err)
		}
	}
	for i, s := range seen {
		if *s.Temperature == 0.9 || string(s.Extra["k"]) == `"X"` || len(s.Extra) != 1 || s.ExtraHeaders["h"] == "2" {
			t.Fatalf("request %d carries the caller's later changes: %+v", i, s)
		}
	}
	// The second request saw the Agent's own, unscribbled settings.
	s := seen[1]
	if *s.Temperature != 0.5 && *s.Temperature != 0.1 {
		t.Fatalf("unexpected temperature %v", *s.Temperature)
	}
}

func TestContractModelSettingsRequestsAreIndependent(t *testing.T) {
	temp := 0.5
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Temperature: &temp}))
	var got []float64
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		got = append(got, *req.Settings.Temperature)
		*req.Settings.Temperature = 0.99
		return faketest.TextResponse("ok"), nil
	})
	for range 3 {
		if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
			t.Fatal(err)
		}
	}
	for i, v := range got {
		if v != 0.5 {
			t.Fatalf("request %d saw temperature %v, want 0.5", i, v)
		}
	}
}

func TestContractAccessorsReturnCopies(t *testing.T) {
	ig, err := guardrail.NewInput("in", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil })
	if err != nil {
		t.Fatal(err)
	}
	og, err := guardrail.OutputOf("out", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(ig), agent.WithOutputGuardrails(og))
	a.InputGuardrails()[0] = nil
	a.OutputGuardrails()[0] = nil
	if a.InputGuardrails()[0] == nil || a.OutputGuardrails()[0] == nil {
		t.Fatal("guardrail accessors share their slice with the Agent")
	}
	// The guardrail objects themselves are copies as well.
	*a.InputGuardrails()[0] = guardrail.Input{}
	*a.OutputGuardrails()[0] = guardrail.Output{}
	if !a.InputGuardrails()[0].Valid() || !a.OutputGuardrails()[0].Valid() {
		t.Fatal("guardrail accessors share their objects with the Agent")
	}
	if got := mustAgent(t, "b", agent.WithModel("m")).HostedTools(); got != nil {
		t.Fatalf("HostedTools of an agent without any = %v, want nil", got)
	}
}

func TestContractOptionSlicesCopiedWhenApplied(t *testing.T) {
	t1 := valTool(t, "one", "1")
	t2 := valTool(t, "two", "2")
	tools := []*tool.Function{t1}
	fired, other := 0, 0
	hk := []hooks.Hooks{{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { fired++; return nil }}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(tools...), agent.WithHooks(hk...))
	tools[0] = t2
	hk[0] = hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { other++; return nil }}
	if a.Tools()[0].Name() != "one" {
		t.Fatal("Agent shares the caller's tools slice after agent.New")
	}
	r := contractRunner(t, textFn("ok"))
	if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
		t.Fatal(err)
	}
	if fired != 1 || other != 0 {
		t.Fatalf("hooks fired %d, replaced hook fired %d; want 1 and 0", fired, other)
	}
}

// --- ownership: output types ---

type contractOut struct {
	Name string            `json:"name"`
	Tags map[string]string `json:"tags,omitempty"`
	Sub  *contractOutSub   `json:"sub,omitempty"`
}

type contractOutSub struct {
	N int `json:"n"`
}

func TestContractOutputTypeSchemaIsCopiedBothWays(t *testing.T) {
	raw := []byte(`{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}`)
	want := string(raw)
	ot, err := output.TypeOf[contractOut](raw)
	if err != nil {
		t.Fatal(err)
	}
	for i := range raw {
		raw[i] = 'x'
	}
	if got := string(ot.Schema()); got != want {
		t.Fatalf("output.TypeOf kept the caller's slice: %s", got)
	}
	s := ot.Schema()
	s[0] = 'x'
	if got := string(ot.Schema()); got != want {
		t.Fatalf("Schema returned shared storage: %s", got)
	}
	// The provider's copy is private as well.
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot))
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		if string(req.Output.Schema) != want {
			return model.Response{}, fmt.Errorf("provider saw %s", req.Output.Schema)
		}
		req.Output.Schema[0] = 'x'
		return faketest.TextResponse(`{"name":"n"}`), nil
	})
	for range 2 {
		if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
			t.Fatal(err)
		}
	}
}

func TestContractOutputTypeValuesAreFresh(t *testing.T) {
	ot, err := output.TypeFor[*contractOut]()
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot))
	r := contractRunner(t, textFn(`{"name":"n","tags":{"a":"b"},"sub":{"n":1}}`))
	var vals []*contractOut
	for range 2 {
		res, err := r.Run(context.Background(), a, items.UserMessage("x"))
		if err != nil {
			t.Fatal(err)
		}
		v, err := agent.FinalOutputAs[*contractOut](res)
		if err != nil {
			t.Fatal(err)
		}
		// FinalOutputAs does not copy: it is the value held by the result.
		if v != res.FinalOutputValue.(*contractOut) {
			t.Fatal("FinalOutputAs copied the value")
		}
		vals = append(vals, v)
	}
	vals[0].Tags["a"] = "changed"
	vals[0].Sub.N = 99
	if vals[1].Tags["a"] != "b" || vals[1].Sub.N != 1 || vals[0] == vals[1] {
		t.Fatal("two Runs share a decoded final value")
	}
}

func TestContractOutputGuardrailValueIsIndependent(t *testing.T) {
	ot, err := output.TypeFor[*contractOut]()
	if err != nil {
		t.Fatal(err)
	}
	var first, second *contractOut
	g1, _ := guardrail.OutputOf("g1", func(_ context.Context, in guardrail.OutputData[*contractOut]) (guardrail.Result, error) {
		first = in.Output
		in.Output.Tags["a"] = "scribble"
		in.Output.Sub.N = 42
		return guardrail.Result{}, nil
	})
	g2, _ := guardrail.OutputOf("g2", func(_ context.Context, in guardrail.OutputData[*contractOut]) (guardrail.Result, error) {
		second = in.Output
		if in.Output.Tags["a"] != "b" || in.Output.Sub.N != 1 {
			return guardrail.Result{}, errors.New("guardrail saw another guardrail's changes")
		}
		return guardrail.Result{}, nil
	})
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot), agent.WithOutputGuardrails(g1, g2))
	r := contractRunner(t, textFn(`{"name":"n","tags":{"a":"b"},"sub":{"n":1}}`))
	res, err := r.Run(context.Background(), a, items.UserMessage("x"))
	if err != nil {
		t.Fatal(err)
	}
	v := res.FinalOutputValue.(*contractOut)
	if v.Tags["a"] != "b" || v.Sub.N != 1 || v == first || first == second {
		t.Fatalf("guardrail changed the result or shared a value: %+v", v)
	}
}

func TestContractInputGuardrailPartsArePrivate(t *testing.T) {
	var seen [][]byte
	scribble, _ := guardrail.NewInput("scribble", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		in.Parts[0].Data[0] = 'X'
		return guardrail.Result{}, nil
	})
	look, _ := guardrail.NewInput("look", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		seen = append(seen, bytes.Clone(in.Parts[0].Data))
		return guardrail.Result{}, nil
	})
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(scribble, look))
	var reqData []byte
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		reqData = bytes.Clone(req.Items[0].Content.Parts[0].Data)
		return faketest.TextResponse("ok"), nil
	})
	msg := items.Message{Text: "t", Parts: []items.ContentPart{items.ImageData("image/png", []byte("abc"))}}
	if _, err := r.Run(context.Background(), a, msg); err != nil {
		t.Fatal(err)
	}
	if string(seen[0]) != "abc" || string(reqData) != "abc" || string(msg.Parts[0].Data) != "abc" {
		t.Fatalf("a guardrail's changes leaked: guardrail %q, request %q, message %q", seen[0], reqData, msg.Parts[0].Data)
	}
}

func TestContractToolsToFinalOutputInputIsPrivate(t *testing.T) {
	echo := valTool(t, "echo", "result")
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(echo), agent.WithToolUseBehavior(agent.ToolsToFinalOutput(
		func(_ context.Context, in agent.ToolResultsInput) (agent.ToolUseDecision, error) {
			in.Results[0].Call.Arguments[0] = 'X'
			in.Results[0].Call.Name = "changed"
			in.Results[0].Result.Output = "changed"
			return agent.ToolUseDecision{Final: true, Output: "done"}, nil
		})))
	r := contractRunner(t, func(context.Context, model.Request) (model.Response, error) {
		return callResp("c1", "echo", `{}`), nil
	})
	res, err := r.Run(context.Background(), a, items.UserMessage("x"))
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range res.NewItems() {
		if it.ToolCall != nil && (it.ToolCall.Name != "echo" || string(it.ToolCall.Arguments) != `{}`) {
			t.Fatalf("recorded call changed: %+v", it.ToolCall)
		}
		if it.ToolResult != nil && it.ToolResult.Output != `"result"` {
			t.Fatalf("recorded result changed: %+v", it.ToolResult)
		}
	}
}

func TestContractHandoffCallbackCallIsPrivate(t *testing.T) {
	dest := mustAgent(t, "Dest", agent.WithModel("dest"))
	h := agent.HandoffTo(dest, agent.WithHandoffCallback(func(_ context.Context, in agent.HandoffCallbackInput) error {
		in.Call.Arguments[0] = 'X'
		in.Call.Name = "changed"
		return nil
	}))
	src := mustAgent(t, "Src", agent.WithModel("src"), agent.WithHandoffs(h))
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model == "src" {
			return callResp("c1", "transfer_to_dest", `{}`), nil
		}
		return faketest.TextResponse("ok"), nil
	})
	res, err := r.Run(context.Background(), src, items.UserMessage("x"))
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range res.History() {
		if it.ToolCall != nil && (it.ToolCall.Name != "transfer_to_dest" || string(it.ToolCall.Arguments) != `{}`) {
			t.Fatalf("recorded handoff call changed: %+v", it.ToolCall)
		}
	}
}

func TestContractHandoffInputFilterResultIsCopied(t *testing.T) {
	echo := valTool(t, "echo", "r")
	dest := mustAgent(t, "Dest", agent.WithModel("dest"), agent.WithTools(echo))
	var kept []items.Item
	h := agent.HandoffTo(dest, agent.WithHandoffInputFilter(func(_ context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
		kept = in.History
		return in, nil
	}))
	src := mustAgent(t, "Src", agent.WithModel("src"), agent.WithHandoffs(h))
	var second []items.Item
	calls := 0
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		switch req.Model {
		case "src":
			return callResp("c1", "transfer_to_dest", `{}`), nil
		default:
			calls++
			if calls == 1 {
				// The filter's retained slice changes after the filter
				// returned, between two requests of the destination.
				kept[0].Text = "TAMPERED"
				return callResp("c2", "echo", `{}`), nil
			}
			second = req.Items
			return faketest.TextResponse("ok"), nil
		}
	})
	if _, err := r.Run(context.Background(), src, items.UserMessage("original")); err != nil {
		t.Fatal(err)
	}
	if len(second) == 0 || second[0].Text != "original" {
		t.Fatalf("filter's retained history leaked into the request: %+v", second)
	}
}

func TestContractHandoffInputOfCopiesSchemaAndDecodesFresh(t *testing.T) {
	type args struct {
		Tags map[string]string `json:"tags"`
	}
	raw := []byte(`{"type":"object","properties":{"tags":{"type":"object"}},"required":["tags"]}`)
	want := string(raw)
	var lens []int
	opt := agent.WithHandoffInputOf(raw, func(_ context.Context, _ agent.HandoffCallbackInput, a args) error {
		lens = append(lens, len(a.Tags))
		a.Tags["scribble"] = "x"
		return nil
	})
	for i := range raw {
		raw[i] = 'x'
	}
	dest := mustAgent(t, "Dest", agent.WithModel("dest"))
	src := mustAgent(t, "Src", agent.WithModel("src"), agent.WithHandoffs(agent.HandoffTo(dest, opt)))
	var params string
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model == "src" {
			params = string(req.Tools[0].Parameters)
			return callResp("c1", "transfer_to_dest", `{"tags":{"a":"b"}}`), nil
		}
		return faketest.TextResponse("ok"), nil
	})
	for range 2 {
		if _, err := r.Run(context.Background(), src, items.UserMessage("x")); err != nil {
			t.Fatal(err)
		}
	}
	if params != want {
		t.Fatalf("handoff schema = %s, want the schema as given", params)
	}
	if len(lens) != 2 || lens[0] != 1 || lens[1] != 1 {
		t.Fatalf("callbacks saw map sizes %v, want [1 1]", lens)
	}
}

func TestContractAgentToolExtractorCallIsPrivate(t *testing.T) {
	helper := mustAgent(t, "Helper", agent.WithModel("helper"))
	at := mustAgentTool(t, helper, agent.WithAgentToolOutputExtractor(func(_ context.Context, in agent.AgentToolOutputInput) (string, error) {
		in.Call.Arguments[0] = 'X'
		in.Call.Name = "changed"
		in.Result.FinalOutput = "changed"
		return "extracted", nil
	}))
	main := mustAgent(t, "Main", agent.WithModel("main"), agent.WithAgentTools(at))
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model == "main" && len(req.Items) == 1 {
			return callResp("c1", "helper", `{"input":"q"}`), nil
		}
		return faketest.TextResponse("done"), nil
	})
	res, err := r.Run(context.Background(), main, items.UserMessage("x"))
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range res.History() {
		if it.ToolCall != nil && (it.ToolCall.Name != "helper" || string(it.ToolCall.Arguments) != `{"input":"q"}`) {
			t.Fatalf("recorded call changed: %+v", it.ToolCall)
		}
	}
}

func TestContractStopAtToolsCopiesNamesOfRegisteredBehavior(t *testing.T) {
	names := []string{"echo"}
	b := agent.StopAtTools(names...)
	names[0] = "other"
	if _, err := agent.New("a", agent.WithModel("m"), agent.WithTools(valTool(t, "echo", "x")), agent.WithToolUseBehavior(b)); err != nil {
		t.Fatalf("StopAtTools shares the caller's slice: %v", err)
	}
}

// --- zero values and nil ---

func TestContractZeroValuesAreRejected(t *testing.T) {
	good := mustAgent(t, "good", agent.WithModel("m"))
	ctx := context.Background()
	r := contractRunner(t, textFn("ok"))

	for name, ag := range map[string]*agent.Agent{"zero": {}, "nil": nil} {
		if _, err := r.Run(ctx, ag, items.UserMessage("x")); !errors.Is(err, agent.ErrInvalid) {
			t.Errorf("Run with %s agent: %v, want agent.ErrInvalid", name, err)
		}
		if _, err := agent.New("a", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(ag))); !errors.Is(err, agent.ErrInvalid) {
			t.Errorf("HandoffTo %s agent: %v, want agent.ErrInvalid", name, err)
		}
		if _, err := agent.NewAgentTool(ag); !errors.Is(err, agent.ErrInvalidAgentTool) {
			t.Errorf("NewAgentTool %s agent: %v, want agent.ErrInvalidAgentTool", name, err)
		}
	}
	// Accessors of a zero Agent return zero values and do not panic.
	var za agent.Agent
	if za.Name() != "" || za.ID() != "" || za.Model() != "" || za.Instructions() != "" ||
		za.HostedTools() != nil || za.OutputType() != nil || za.HasInstructionsFunc() || za.Info().Name != "" ||
		len(za.InputGuardrails()) != 0 || len(za.OutputGuardrails()) != 0 {
		t.Fatalf("zero Agent accessors returned values: %+v", za)
	}

	rejections := map[string]agent.Option{
		"zero handoff":        agent.WithHandoffs(&agent.Handoff{}),
		"nil handoff":         agent.WithHandoffs(nil),
		"zero agent tool":     agent.WithAgentTools(&agent.AgentTool{}),
		"nil agent tool":      agent.WithAgentTools(nil),
		"zero output type":    agent.WithOutputType(&output.Type{}),
		"nil output type":     agent.WithOutputType(nil),
		"zero input guard":    agent.WithInputGuardrails(&guardrail.Input{}),
		"nil input guard":     agent.WithInputGuardrails(nil),
		"zero output guard":   agent.WithOutputGuardrails(&guardrail.Output{}),
		"nil output guard":    agent.WithOutputGuardrails(nil),
		"nil ref":             agent.WithRef(nil),
		"nil tool":            agent.WithTools(nil),
		"zero tool":           agent.WithTools(&tool.Function{}),
		"nil instructionfunc": agent.WithInstructionsFunc(nil),
	}
	for name, opt := range rejections {
		if _, err := agent.New("a", agent.WithModel("m"), opt); !errors.Is(err, agent.ErrInvalid) {
			t.Errorf("%s: %v, want agent.ErrInvalid", name, err)
		}
	}
	if _, err := agent.New("a", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(&agent.Ref{}))); !errors.Is(err, agent.ErrInvalid) {
		t.Errorf("zero agent.Ref: %v, want agent.ErrInvalid", err)
	}
	if _, err := agent.NewAgentToolRef(&agent.Ref{}); !errors.Is(err, agent.ErrInvalidAgentTool) {
		t.Errorf("zero agent.Ref for AgentTool: %v, want agent.ErrInvalidAgentTool", err)
	}
	if _, err := agent.NewAgentToolRef(nil); !errors.Is(err, agent.ErrInvalidAgentTool) {
		t.Errorf("nil agent.Ref for AgentTool: %v, want agent.ErrInvalidAgentTool", err)
	}

	// A zero agent.Ref is an unbound ref with an empty name.
	var ref agent.Ref
	if ref.Name() != "" || ref.Agent() != nil {
		t.Fatal("zero agent.Ref is not an unbound, unnamed ref")
	}
	// The zero ToolUseBehavior is RunLLMAgain and valid.
	if _, err := agent.New("a", agent.WithModel("m"), agent.WithToolUseBehavior(agent.ToolUseBehavior{})); err != nil {
		t.Fatalf("zero ToolUseBehavior: %v", err)
	}
	// Zero enum values are the documented defaults.
	if ToolErrorAction(0) != AbortExecution {
		t.Fatal("zero behaviors are not the documented defaults")
	}
	// A zero guardrail.Result passes.
	pass, _ := guardrail.NewInput("zero", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil })
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(pass))
	if _, err := r.Run(ctx, a, items.UserMessage("x")); err != nil {
		t.Fatalf("zero guardrail.Result did not pass: %v", err)
	}
	_ = good
}

func TestContractNilOptionsAreErrors(t *testing.T) {
	good := mustAgent(t, "t", agent.WithModel("m"))
	if _, err := agent.NewAgentTool(good, nil); !errors.Is(err, agent.ErrInvalidAgentTool) {
		t.Errorf("nil AgentToolOption: %v", err)
	}
	if _, err := guardrail.NewInput("g", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil }, nil); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("nil guardrail.InputOption: %v", err)
	}
	if _, err := output.TypeOf[contractOut](json.RawMessage(`{"type":"object"}`), nil); !errors.Is(err, output.ErrInvalidType) {
		t.Errorf("nil output.Option: %v", err)
	}
	if _, err := agent.New("a", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(good, nil))); !errors.Is(err, agent.ErrInvalid) {
		t.Errorf("nil HandoffOption: %v", err)
	}
}

// --- errors ---

func TestContractConstructorErrorsMatchSentinels(t *testing.T) {
	good := mustAgent(t, "t", agent.WithModel("m"))
	type unsupported struct{ C chan int }
	noop := func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil }

	check := func(name string, err error, targets ...error) {
		t.Helper()
		if err == nil {
			t.Errorf("%s: no error", name)
			return
		}
		wrapped := fmt.Errorf("layer 2: %w", fmt.Errorf("layer 1: %w", err))
		for _, target := range targets {
			if !errors.Is(err, target) || !errors.Is(wrapped, target) {
				t.Errorf("%s: %v does not match %v (directly and through wrapping)", name, err, target)
			}
		}
	}
	_, err := agent.New("", agent.WithModel("m"))
	check("agent.New empty name", err, agent.ErrInvalid)
	_, err = agent.New("a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool("nope")}))
	check("agent.New bad tool choice", err, agent.ErrInvalid, model.ErrInvalidSettings)
	_, err = agent.New("a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Retry: &model.Retry{MaxRetries: -1}}))
	check("agent.New bad settings", err, agent.ErrInvalid, model.ErrInvalidSettings)
	_, err = agent.New("a", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(good, agent.WithHandoffInputFor(func(context.Context, agent.HandoffCallbackInput, unsupported) error { return nil }))))
	check("handoff input without schema", err, agent.ErrInvalid, schema.ErrGeneration)
	_, err = agent.New("a", agent.WithModel("m"), agent.WithToolUseBehavior(agent.StopAtTools("missing")))
	check("StopAtTools unknown", err, agent.ErrInvalid)
	_, err = agent.New("a", agent.WithModel("m"), agent.WithToolUseBehavior(agent.ToolsToFinalOutput(nil)))
	check("ToolsToFinalOutput nil", err, agent.ErrInvalid)
	_, err = agent.NewAgentTool(good, agent.WithAgentToolMaxTurns(0))
	check("NewAgentTool max turns", err, agent.ErrInvalidAgentTool)
	_, err = agent.NewAgentTool(good, agent.WithAgentToolIsEnabled(nil))
	check("NewAgentTool nil is-enabled", err, agent.ErrInvalidAgentTool)
	_, err = agent.NewAgentTool(good, agent.WithAgentToolInputGuardrails(nil))
	check("NewAgentTool nil guardrail", err, agent.ErrInvalidAgentTool)
	_, err = guardrail.NewInput("bad name!", noop)
	check("guardrail.NewInput name", err, guardrail.ErrInvalid)
	_, err = guardrail.NewInput("ok", nil)
	check("guardrail.NewInput nil fn", err, guardrail.ErrInvalid)
	_, err = guardrail.OutputOf[string]("ok", nil)
	check("guardrail.OutputOf nil fn", err, guardrail.ErrInvalid)
	_, err = output.TypeOf[contractOut](nil)
	check("output.TypeOf nil schema", err, output.ErrInvalidType)
	_, err = output.TypeOf[int](json.RawMessage(`{"type":"object"}`))
	check("output.TypeOf int", err, output.ErrInvalidType)
	_, err = output.TypeOf[contractOut](json.RawMessage(`{"type":"object"}`), output.WithSchemaName("bad name"))
	check("output.TypeOf name", err, output.ErrInvalidType)
	_, err = output.TypeFor[unsupported]()
	check("output.TypeFor unsupported", err, output.ErrInvalidType, schema.ErrGeneration)
	_, err = agent.FinalOutputAs[int](nil)
	check("FinalOutputAs nil", err, agent.ErrFinalOutputType)
	_, err = agent.FinalOutputAs[int](&agent.Result{FinalOutputValue: "text"})
	check("FinalOutputAs mismatch", err, agent.ErrFinalOutputType)
	if v, err := agent.FinalOutputAs[string](&agent.Result{FinalOutputValue: "text"}); err != nil || v != "text" {
		t.Errorf("FinalOutputAs string = %q, %v", v, err)
	}
	// A pointer type is not dereferenced.
	if _, err := agent.FinalOutputAs[contractOut](&agent.Result{FinalOutputValue: &contractOut{}}); !errors.Is(err, agent.ErrFinalOutputType) {
		t.Errorf("FinalOutputAs without dereferencing: %v", err)
	}
	_, err = New(WithToolErrorPolicy(ToolErrorPolicy{NotFound: 9}))
	check("WithToolErrorPolicy", err, ErrInvalidConfig)
}

func TestContractFailedNewAgentReturnsNilAndBindsNothing(t *testing.T) {
	ref := agent.NewRef("a")
	a, err := agent.New("a", agent.WithModel("m"), agent.WithRef(ref), agent.WithToolUseBehavior(agent.StopAtTools("missing")))
	if a != nil || !errors.Is(err, agent.ErrInvalid) || ref.Agent() != nil {
		t.Fatalf("agent %v, err %v, bound %v", a, err, ref.Agent())
	}
}

func TestContractRuntimeErrorsMatchThroughWrapping(t *testing.T) {
	ctx := context.Background()
	text := textFn("ok")
	boom := errors.New("boom")
	wrap := func(err error) error { return fmt.Errorf("app: %w", fmt.Errorf("run: %w", err)) }

	fail, _ := guardrail.NewInput("fail", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, boom })
	trip, _ := guardrail.NewInput("trip", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: true, Info: "why"}, nil
	})
	r := contractRunner(t, text)

	_, err := r.Run(ctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(fail)), items.UserMessage("x"))
	var ge *guardrail.Error
	if !errors.As(wrap(err), &ge) || !errors.Is(wrap(err), boom) || ge.Guardrail != "fail" {
		t.Errorf("guardrail failure: %v", err)
	}
	_, err = r.Run(ctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(trip)), items.UserMessage("x"))
	var te *guardrail.TripwireError
	if !errors.As(wrap(err), &te) || te.Info != "why" {
		t.Errorf("guardrail tripwire: %v", err)
	}
	_, err = r.Run(ctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) { return "", boom })), items.UserMessage("x"))
	var ie *agent.InstructionsError
	if !errors.As(wrap(err), &ie) || !errors.Is(wrap(err), boom) {
		t.Errorf("instructions failure: %v", err)
	}
	_, err = r.Run(ctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) { panic("p") })), items.UserMessage("x"))
	if !errors.As(wrap(err), &ie) {
		t.Errorf("instructions panic: %v", err)
	}

	echo := valTool(t, "echo", "r")
	tr := contractRunner(t, func(context.Context, model.Request) (model.Response, error) { return callResp("c", "echo", `{}`), nil })
	_, err = tr.Run(ctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(echo), agent.WithToolUseBehavior(agent.ToolsToFinalOutput(
		func(context.Context, agent.ToolResultsInput) (agent.ToolUseDecision, error) {
			return agent.ToolUseDecision{}, boom
		}))), items.UserMessage("x"))
	var ue *agent.ToolUseBehaviorError
	if !errors.As(wrap(err), &ue) || !errors.Is(wrap(err), boom) {
		t.Errorf("tool use behavior failure: %v", err)
	}

	dest := mustAgent(t, "Dest", agent.WithModel("dest"))
	hr := contractRunner(t, func(context.Context, model.Request) (model.Response, error) {
		return callResp("c", "transfer_to_dest", `{}`), nil
	})
	_, err = hr.Run(ctx, mustAgent(t, "Src", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(dest, agent.WithHandoffCallback(
		func(context.Context, agent.HandoffCallbackInput) error { return boom })))), items.UserMessage("x"))
	var he *agent.HandoffError
	if !errors.As(wrap(err), &he) || !errors.Is(wrap(err), boom) || he.Stage != agent.HandoffStageCallback {
		t.Errorf("handoff callback failure: %v", err)
	}

	unknown := contractRunner(t, func(context.Context, model.Request) (model.Response, error) { return callResp("c", "nope", `{}`), nil })
	_, err = unknown.Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("x"))
	if !errors.Is(wrap(err), ErrToolNotFound) {
		t.Errorf("unknown tool: %v", err)
	}

	sr := contractRunner(t, textFn(`{"nope":1}`))
	ot, _ := output.TypeFor[contractOut]()
	_, err = sr.Run(ctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot)), items.UserMessage("x"))
	var fe *output.Error
	if !errors.As(wrap(err), &fe) {
		t.Errorf("final output: %v", err)
	}

	// Cancellation takes precedence over a callback's error.
	cctx, cancel := context.WithCancel(ctx)
	cfail, _ := guardrail.NewInput("cancel", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		cancel()
		return guardrail.Result{}, boom
	})
	_, err = r.Run(cctx, mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(cfail)), items.UserMessage("x"))
	if !errors.Is(err, context.Canceled) || errors.As(err, &ge) {
		t.Errorf("cancelled guardrail: %v", err)
	}
}

func TestContractAgentToolOutputErrorMatches(t *testing.T) {
	helper := mustAgent(t, "Helper", agent.WithModel("helper"))
	boom := errors.New("boom")
	at := mustAgentTool(t, helper, agent.WithAgentToolOutputExtractor(func(context.Context, agent.AgentToolOutputInput) (string, error) { return "", boom }))
	main := mustAgent(t, "Main", agent.WithModel("main"), agent.WithAgentTools(at))
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		if req.Model == "main" {
			return callResp("c1", "helper", `{"input":"q"}`), nil
		}
		return faketest.TextResponse("done"), nil
	})
	_, err := r.Run(context.Background(), main, items.UserMessage("x"))
	var oe *agent.AgentToolOutputError
	if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, agent.ErrAgentToolOutputFailed) || !errors.As(err, &oe) || !errors.Is(fmt.Errorf("w: %w", err), boom) {
		t.Fatalf("extractor failure: %v", err)
	}
}

// --- concurrency ---

// TestContractAgentSharedByConcurrentRuns uses one Agent graph with every
// kind of registered component from many goroutines. Run with -race.
func TestContractAgentSharedByConcurrentRuns(t *testing.T) {
	echo := valTool(t, "echo", "r")
	ot, err := output.TypeFor[*contractOut]()
	if err != nil {
		t.Fatal(err)
	}
	ig, _ := guardrail.NewInput("in", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{Info: in.Input}, nil
	}, guardrail.WithParallel())
	ig2, _ := guardrail.NewInput("in2", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	og, _ := guardrail.OutputOf("out", func(_ context.Context, in guardrail.OutputData[*contractOut]) (guardrail.Result, error) {
		in.Output.Tags["touched"] = "yes"
		return guardrail.Result{}, nil
	})
	structured := mustAgent(t, "Structured", agent.WithModel("structured"), agent.WithOutputType(ot), agent.WithOutputGuardrails(og))
	helper := mustAgent(t, "Helper", agent.WithModel("helper"))
	at := mustAgentTool(t, helper, agent.WithAgentToolOutputExtractor(func(_ context.Context, in agent.AgentToolOutputInput) (string, error) {
		return in.Result.FinalOutput + "!", nil
	}), agent.WithAgentToolIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) { return true, nil }))
	ref := agent.NewRef("Dest")
	dest := mustAgent(t, "Dest", agent.WithModel("dest"), agent.WithRef(ref), agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) { return "dyn", nil }))
	main := mustAgent(t, "Main", agent.WithModel("main"),
		agent.WithTools(echo), agent.WithAgentTools(at),
		agent.WithHandoffs(agent.HandoffToRef(ref, agent.WithHandoffCallback(func(context.Context, agent.HandoffCallbackInput) error { return nil }),
			agent.WithHandoffInputFilter(agent.RemoveAllTools)), agent.HandoffTo(structured)),
		agent.WithInputGuardrails(ig, ig2),
		agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) { return "i", nil }),
		agent.WithToolUseBehavior(agent.ToolsToFinalOutput(func(_ context.Context, in agent.ToolResultsInput) (agent.ToolUseDecision, error) {
			return agent.ToolUseDecision{}, nil
		})))
	_ = dest

	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		last := req.Items[len(req.Items)-1]
		switch req.Model {
		case "main":
			if last.Kind == items.ItemToolResult {
				if strings.Contains(last.ToolResult.CallID, "h") {
					return faketest.TextResponse("unreachable"), nil
				}
				return callResp("h1", "transfer_to_dest", `{}`), nil
			}
			if len(req.Items) > 1 {
				return faketest.TextResponse("main done"), nil
			}
			return faketest.ResponseOf(
				faketest.CallOutput("o1", items.FunctionCall{ID: "e1", Name: "echo", Arguments: json.RawMessage(`{}`)}),
				faketest.CallOutput("o2", items.FunctionCall{ID: "e2", Name: "helper", Arguments: json.RawMessage(`{"input":"q"}`)}),
			), nil
		case "structured":
			return faketest.TextResponse(`{"name":"n","tags":{"a":"b"},"sub":{"n":1}}`), nil
		default:
			return faketest.TextResponse(req.Model + " ok"), nil
		}
	})

	var wg sync.WaitGroup
	for i := range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			start := main
			if i%4 == 3 {
				start = structured
			}
			res, err := r.Run(context.Background(), start, items.UserMessage(fmt.Sprintf("input %d", i)))
			if err != nil {
				t.Errorf("run %d: %v", i, err)
				return
			}
			if start == structured {
				v, err := agent.FinalOutputAs[*contractOut](res)
				if err != nil || v.Tags["a"] != "b" || len(v.Tags) != 1 {
					t.Errorf("run %d: structured output %+v, %v", i, v, err)
				}
			}
			_ = main.Name() + main.Model() + start.Instructions()
			_ = main.InputGuardrails()
			_ = ot.Schema()
		}()
	}
	wg.Wait()
}

func TestContractOutputTypeConcurrentDecode(t *testing.T) {
	ot, err := output.TypeFor[*contractOut]()
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot))
	r := contractRunner(t, textFn(`{"name":"n","tags":{"a":"b"},"sub":{"n":1}}`))
	var wg sync.WaitGroup
	for range 16 {
		spawn(&wg, func() {
			res, err := r.Run(context.Background(), a, items.UserMessage("x"))
			if err != nil {
				t.Error(err)
				return
			}
			v, _ := agent.FinalOutputAs[*contractOut](res)
			v.Tags["a"] = "mine" // owned by this result alone
			v.Sub.N++
		})
	}
	wg.Wait()
}

func TestContractFinalOutputAsConcurrentReads(t *testing.T) {
	res := &agent.Result{FinalOutputValue: &contractOut{Name: "n"}}
	var wg sync.WaitGroup
	for range 16 {
		spawn(&wg, func() {
			v, err := agent.FinalOutputAs[*contractOut](res)
			if err != nil || v.Name != "n" {
				t.Error(err)
			}
		})
	}
	wg.Wait()
}

func TestContractAgentRefConcurrentUse(t *testing.T) {
	ref := agent.NewRef("T")
	h := agent.HandoffToRef(ref)
	at, err := agent.NewAgentToolRef(ref)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		spawn(&wg, func() {
			for range 100 {
				_ = ref.Agent()
				_ = ref.Name()
				_ = at.Name()
				_ = h
			}
		})
	}
	a := mustAgent(t, "T", agent.WithModel("m"), agent.WithRef(ref))
	wg.Wait()
	if ref.Agent() != a {
		t.Fatal("ref not bound")
	}
	// Concurrent attempts to bind one ref: exactly one succeeds.
	ref2 := agent.NewRef("U")
	var ok sync.WaitGroup
	results := make(chan error, 8)
	for range 8 {
		ok.Add(1)
		go func() {
			defer ok.Done()
			_, err := agent.New("U", agent.WithModel("m"), agent.WithRef(ref2))
			results <- err
		}()
	}
	ok.Wait()
	close(results)
	wins := 0
	for err := range results {
		if err == nil {
			wins++
		} else if !errors.Is(err, agent.ErrInvalid) {
			t.Errorf("unexpected error %v", err)
		}
	}
	if wins != 1 {
		t.Fatalf("%d Agents bound one ref, want 1", wins)
	}
}

func TestContractOptionsReusableAcrossConstructions(t *testing.T) {
	opts := []agent.Option{agent.WithModel("m"), agent.WithTools(valTool(t, "echo", "r")), agent.WithInstructions("i")}
	var wg sync.WaitGroup
	for i := range 8 {
		spawn(&wg, func() {
			a, err := agent.New(fmt.Sprintf("a%d", i), opts...)
			if err != nil || a.Instructions() != "i" {
				t.Errorf("agent.New: %v", err)
			}
		})
	}
	wg.Wait()
}

// spawn runs f on a new goroutine tracked by wg.
func spawn(wg *sync.WaitGroup, f func()) {
	wg.Add(1)
	go func() {
		defer wg.Done()
		f()
	}()
}

// An Agent keeps copies of the objects registered on it: assigning to the
// caller's values after agent.New, or to what an accessor returns, changes
// nothing about the Agent or the Runs that use it.
func TestContractRegisteredObjectsAreCopies(t *testing.T) {
	ig, err := guardrail.NewInput("in", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil })
	if err != nil {
		t.Fatal(err)
	}
	og, err := guardrail.OutputOf("out", func(context.Context, guardrail.OutputData[any]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fn := valTool(t, "fn", "r")
	at := mustAgentTool(t, mustAgent(t, "Inner", agent.WithModel("m")))
	target := mustAgent(t, "Target", agent.WithModel("m"))
	ho := agent.HandoffTo(target)
	ot := mustWeatherOut(t)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(ig), agent.WithOutputGuardrails(og),
		agent.WithTools(fn), agent.WithAgentTools(at), agent.WithHandoffs(ho), agent.WithOutputType(ot))

	// Overwrite every caller-held object, and what the accessors return.
	*ig, *og, *fn, *at, *ho, *ot = guardrail.Input{}, guardrail.Output{}, tool.Function{}, agent.AgentTool{}, agent.Handoff{}, output.Type{}
	*a.InputGuardrails()[0] = guardrail.Input{}
	*a.OutputGuardrails()[0] = guardrail.Output{}
	*a.OutputType() = output.Type{}

	if a.OutputType() == nil || a.OutputType().Name() == "" || !a.InputGuardrails()[0].Valid() || !a.OutputGuardrails()[0].Valid() {
		t.Fatal("the Agent changed after its registered objects were overwritten")
	}
	var names []string
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		for _, d := range req.Tools {
			names = append(names, d.Name)
		}
		return faketest.TextResponse(`{"city":"x","temp_c":1}`), nil
	})
	if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
		t.Fatal(err)
	}
	if len(names) != 3 {
		t.Fatalf("tools offered to the model = %v, want the function tool, the AgentTool, and the handoff", names)
	}
}

// Options copy their arguments when they are built, not when agent.New applies
// them: a change between the two must not reach the Agent.
func TestContractOptionsCopyWhenBuilt(t *testing.T) {
	temp := 0.5
	settings := model.Settings{Temperature: &temp, ExtraHeaders: map[string]string{"h": "1"}}
	cfg := json.RawMessage(`{"a":1}`)
	hosted := []model.HostedTool{{Provider: "p", Type: "t", Config: cfg}}
	fired, replaced := 0, 0
	hk := []hooks.Hooks{{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { fired++; return nil }}}
	ig, err := guardrail.NewInput("in", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil })
	if err != nil {
		t.Fatal(err)
	}

	optSettings := agent.WithModelSettings(settings)
	optHosted := agent.WithHostedTools(hosted...)
	optHooks := agent.WithHooks(hk...)
	optGuard := agent.WithInputGuardrails(ig)

	temp = 0.9
	settings.ExtraHeaders["h"] = "2"
	cfg[5] = '9'
	hosted[0] = model.HostedTool{Provider: "other"}
	hk[0] = hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { replaced++; return nil }}
	*ig = guardrail.Input{}

	a := mustAgent(t, "a", agent.WithModel("m"), optSettings, optHooks, optGuard)
	hostedAgent := mustAgent(t, "h", agent.WithModel("m"), optHosted)
	var seen model.Settings
	r := contractRunner(t, func(_ context.Context, req model.Request) (model.Response, error) {
		seen = model.CloneSettings(req.Settings)
		return faketest.TextResponse("ok"), nil
	})
	if _, err := r.Run(context.Background(), a, items.UserMessage("x")); err != nil {
		t.Fatal(err)
	}
	if *seen.Temperature != 0.5 || seen.ExtraHeaders["h"] != "1" {
		t.Fatalf("model settings changed between building and applying the option: %v %v", *seen.Temperature, seen.ExtraHeaders)
	}
	if h := hostedAgent.HostedTools(); len(h) != 1 || h[0].Provider != "p" || string(h[0].Config) != `{"a":1}` {
		t.Fatalf("hosted tools changed between building and applying the option: %+v", h)
	}
	if fired != 1 || replaced != 0 {
		t.Fatalf("hooks fired %d, replaced hook fired %d; want 1 and 0", fired, replaced)
	}
	if !a.InputGuardrails()[0].Valid() {
		t.Fatal("guardrail changed between building and applying the option")
	}
}
