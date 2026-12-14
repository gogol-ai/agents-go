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
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/tool"
)

// constExtractor returns an extractor that always returns out.
func constExtractor(out string) agent.AgentToolOutputExtractor {
	return func(context.Context, agent.AgentToolOutputInput) (string, error) { return out, nil }
}

// extractingFamily is a parent P (model "p") whose AgentTool "ask_c" targets
// C (model "c") through fn.
func extractingFamily(t *testing.T, fn agent.AgentToolOutputExtractor, childOpts ...agent.Option) *agent.Agent {
	t.Helper()
	c := mustAgent(t, "C", append([]agent.Option{agent.WithModel("c")}, childOpts...)...)
	return mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(
		mustAgentTool(t, c, agent.WithAgentToolName("ask_c"), agent.WithAgentToolOutputExtractor(fn))))
}

// --- 1.1 configuration ---

func TestAgentToolOutputExtractorOption(t *testing.T) {
	target := mustAgent(t, "C", agent.WithModel("c"))
	fn := constExtractor("x")
	cases := map[string]struct {
		opts []agent.AgentToolOption
		ok   bool
	}{
		"none":  {nil, true},
		"one":   {[]agent.AgentToolOption{agent.WithAgentToolOutputExtractor(fn)}, true},
		"nil":   {[]agent.AgentToolOption{agent.WithAgentToolOutputExtractor(nil)}, false},
		"twice": {[]agent.AgentToolOption{agent.WithAgentToolOutputExtractor(fn), agent.WithAgentToolOutputExtractor(fn)}, false},
	}
	for name, tc := range cases {
		byAgent, errA := agent.NewAgentTool(target, tc.opts...)
		byRef, errR := agent.NewAgentToolRef(agent.NewRef("C"), tc.opts...)
		for kind, got := range map[string]struct {
			tool *agent.AgentTool
			err  error
		}{"agent": {byAgent, errA}, "ref": {byRef, errR}} {
			if !tc.ok {
				if got.tool != nil || !errors.Is(got.err, agent.ErrInvalidAgentTool) || !strings.HasPrefix(got.err.Error(), "agents: ") {
					t.Errorf("%s/%s: tool = %v, err = %v", name, kind, got.tool, got.err)
				}
				continue
			}
			if got.err != nil || (agentimpl.AgentToolExtractor(got.tool) != nil) != (len(tc.opts) > 0) {
				t.Errorf("%s/%s: tool = %+v, err = %v", name, kind, got.tool, got.err)
			}
		}
	}
}

// --- 1.2 error type ---

func TestAgentToolOutputError(t *testing.T) {
	cause := errors.New("boom")
	e := error(&agent.AgentToolOutputError{Tool: "ask_c", CallID: "1", Err: cause})
	var oe *agent.AgentToolOutputError
	if !errors.Is(e, agent.ErrAgentToolOutputFailed) || !errors.Is(e, cause) || !errors.As(e, &oe) || oe.Tool != "ask_c" || oe.CallID != "1" {
		t.Fatalf("matching: %v", e)
	}
	if got := e.Error(); got != `agents: agent tool output extraction failed: agent tool "ask_c" (call "1"): boom` {
		t.Fatalf("message = %q", got)
	}
	panicked := error(&agent.AgentToolOutputError{Tool: "ask_c", CallID: "1"})
	if got := panicked.Error(); got != `agents: agent tool output extraction failed: agent tool "ask_c" (call "1"): extractor panicked` {
		t.Fatalf("panic message = %q", got)
	}
	for _, err := range []error{e, panicked} {
		for _, other := range []error{ErrAgentToolFailed, hooks.ErrFailed, tool.ErrLimitExceeded, ErrTotalTurnsExceeded,
			ErrToolCallBudgetExceeded, ErrAgentToolDepthExceeded, tool.ErrExecution} {
			if errors.Is(err, other) {
				t.Errorf("%v matches %v", err, other)
			}
		}
		if isFatalToolError(context.Background(), err) {
			t.Errorf("%v is fatal", err)
		}
	}
}

// --- 2.1 invocation ---

func TestAgentToolOutputExtractorVerbatim(t *testing.T) {
	ot, err := output.TypeOf[*forecast](json.RawMessage(weatherOutSchema))
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		childOpts []agent.Option
		answer    string
		fn        agent.AgentToolOutputExtractor
		want      string
	}{
		"text": {nil, "ignored", constExtractor("summary: paid"), "summary: paid"},
		"structured field": {[]agent.Option{agent.WithOutputType(ot)}, `{"city": "Oslo", "temp_c": 3}`,
			func(_ context.Context, in agent.AgentToolOutputInput) (string, error) {
				f, err := agent.FinalOutputAs[*forecast](in.Result)
				if err != nil {
					return "", err
				}
				return f.City, nil
			}, "Oslo"},
		"empty":       {nil, "x", constExtractor(""), ""},
		"json object": {nil, "x", constExtractor(`{"a": 1}`), `{"a": 1}`},
		"at limit":    {nil, "x", constExtractor(strings.Repeat("a", tool.MaxOutputBytes)), strings.Repeat("a", tool.MaxOutputBytes)},
	}
	for name, tc := range cases {
		p := extractingFamily(t, tc.fn, tc.childOpts...)
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("ok")},
			"c": {text(tc.answer)},
		})
		res, err := runWith(t, fake, p, "hi")
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		want := items.FunctionResult{CallID: "1", Output: tc.want}
		if got := requestsFor(fake, "p")[1].Items[2].ToolResult; got == nil || *got != want {
			t.Errorf("%s: request result = %+v", name, got)
		}
		if got := res.History()[2].ToolResult; got == nil || *got != want {
			t.Errorf("%s: history result = %+v", name, got)
		}
	}
}

func TestAgentToolOutputExtractorInput(t *testing.T) {
	ot, err := output.TypeOf[*forecast](json.RawMessage(weatherOutSchema))
	if err != nil {
		t.Fatal(err)
	}
	var (
		got  []agent.AgentToolOutputInput
		runs int
	)
	fn := func(ctx context.Context, in agent.AgentToolOutputInput) (string, error) {
		runs++
		if ctx.Value(ctxKey{}) != "run" {
			t.Error("extractor did not get the Run's context")
		}
		got = append(got, in)
		// A caller's change must not reach the Run.
		in.Call.Arguments[0] = 'X'
		in.Call.ID = "changed"
		return "done", nil
	}
	c := mustAgent(t, "C", agent.WithModel("c"), agent.WithOutputType(ot), agent.WithTools(strTool(t, "c_tool", "r", nil)))
	mid := mustAgent(t, "Mid", agent.WithModel("mid"), agent.WithAgentTools(
		mustAgentTool(t, c, agent.WithAgentToolName("ask_c"), agent.WithAgentToolOutputExtractor(fn))))
	root := mustAgent(t, "Root", agent.WithModel("root"), agent.WithAgentTools(mustAgentTool(t, mid, agent.WithAgentToolName("ask_mid"))))
	fake := routedProvider(map[string][]faketest.Response{
		"root": {calls(atcall("r1", "ask_mid", "outer")), text("end")},
		"mid":  {calls(atcall("m1", "ask_c", "inner")), text("mid answer")},
		"c":    {calls(call("c1", "c_tool", `{}`)), text(`{"city":"Oslo","temp_c":3}`)},
	})
	ctx := context.WithValue(context.Background(), ctxKey{}, "run")
	res, err := mustRunner(t, WithProvider(fake)).Run(ctx, root, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if runs != 1 || len(got) != 1 {
		t.Fatalf("extractor ran %d times", runs)
	}
	in := got[0]
	if in.Agent != mid.Info() || in.Depth != 1 || in.ParentCallID != "r1" {
		t.Errorf("execution info = %+v", in.ExecutionInfo)
	}
	// The recorded call is unchanged by the extractor's writes.
	if rec := requestsFor(fake, "mid")[1].Items[1].ToolCall; rec.ID != "m1" || string(rec.Arguments) != `{"input":"inner"}` {
		t.Errorf("recorded call = %+v", rec)
	}
	if in.Call.Name != "ask_c" {
		t.Errorf("call = %+v", in.Call)
	}
	r := in.Result
	if r.FinalOutput != `{"city":"Oslo","temp_c":3}` || r.LastAgent != c || r.RootTurns != 2 || r.Turns != 4 {
		t.Errorf("result = %+v", r)
	}
	if f, err := agent.FinalOutputAs[*forecast](r); err != nil || f.City != "Oslo" {
		t.Errorf("final output value = %v, %v", f, err)
	}
	var kinds []items.Kind
	for _, it := range r.History() {
		kinds = append(kinds, it.Kind)
	}
	if !reflect.DeepEqual(kinds, []items.Kind{items.ItemUser, items.ItemToolCall, items.ItemToolResult, items.ItemAssistant}) {
		t.Errorf("nested history kinds = %v", kinds)
	}
	h := r.History()
	if h[0].Text != "inner" || h[1].ToolCall.Name != "c_tool" || h[2].ToolResult.CallID != "c1" {
		t.Errorf("nested history = %+v", h)
	}
	if res.FinalOutput != "end" || requestsFor(fake, "mid")[1].Items[2].ToolResult.Output != "done" {
		t.Errorf("run result = %+v", res)
	}
}

type ctxKey struct{}

func TestAgentToolOutputExtractorSkippedOnNestedFailure(t *testing.T) {
	for name, policy := range policies {
		runs := 0
		p := extractingFamily(t, func(context.Context, agent.AgentToolOutputInput) (string, error) { runs++; return "x", nil })
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("recovered")},
			"c": {resp(model.Response{})},
		})
		res, err := runWith(t, fake, p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
		if runs != 0 {
			t.Fatalf("%s: extractor ran %d times", name, runs)
		}
		if policy == AbortExecution {
			if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, model.ErrInvalidResponse) || errors.Is(err, agent.ErrAgentToolOutputFailed) {
				t.Fatalf("%s: err = %v", name, err)
			}
			continue
		}
		if err != nil || res.FinalOutput != "recovered" || !requestsFor(fake, "p")[1].Items[2].ToolResult.IsError {
			t.Fatalf("%s: res = %+v, err = %v", name, res, err)
		}
	}
}

func TestAgentToolOutputExtractorOversized(t *testing.T) {
	for name, policy := range policies {
		p := extractingFamily(t, constExtractor(strings.Repeat("a", tool.MaxOutputBytes+1)))
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("never")},
			"c": {text("small")},
		})
		res, err := runWith(t, fake, p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
		if res != nil || !errors.Is(err, tool.ErrLimitExceeded) || errors.Is(err, ErrAgentToolFailed) ||
			errors.Is(err, agent.ErrAgentToolOutputFailed) || len(requestsFor(fake, "p")) != 1 {
			t.Fatalf("%s: res = %v, err = %v", name, res, err)
		}
	}
}

// --- 2.2 failures ---

func TestAgentToolOutputExtractorFailures(t *testing.T) {
	errBoom := errors.New("boom")
	extractors := map[string]agent.AgentToolOutputExtractor{
		"error": func(context.Context, agent.AgentToolOutputInput) (string, error) { return "partial", errBoom },
		"panic": func(context.Context, agent.AgentToolOutputInput) (string, error) { panic("SECRET-PANIC") },
	}
	for kind, fn := range extractors {
		for name, policy := range policies {
			p := extractingFamily(t, fn)
			fake := routedProvider(map[string][]faketest.Response{
				"p": {calls(atcall("1", "ask_c", "x")), text("recovered")},
				"c": {text("answer")},
			})
			res, err := runWith(t, fake, p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if policy == ReturnErrorToModel {
				if err != nil || res.FinalOutput != "recovered" {
					t.Fatalf("%s/%s: res = %+v, err = %v", kind, name, res, err)
				}
				want := items.FunctionResult{CallID: "1", Output: toolErrorOutput, IsError: true}
				if got := requestsFor(fake, "p")[1].Items[2].ToolResult; *got != want {
					t.Errorf("%s/%s: result = %+v", kind, name, got)
				}
				continue
			}
			var oe *agent.AgentToolOutputError
			if res != nil || !errors.Is(err, tool.ErrExecution) || !errors.Is(err, ErrAgentToolFailed) ||
				!errors.Is(err, agent.ErrAgentToolOutputFailed) || !errors.As(err, &oe) || oe.Tool != "ask_c" || oe.CallID != "1" {
				t.Fatalf("%s/%s: res = %v, err = %v", kind, name, res, err)
			}
			if (kind == "error") != errors.Is(err, errBoom) || (kind == "error") != (oe.Err != nil) {
				t.Errorf("%s/%s: cause = %v", kind, name, oe.Err)
			}
			if strings.Contains(err.Error(), "SECRET-PANIC") || strings.Contains(err.Error(), "partial") ||
				!strings.HasPrefix(err.Error(), "agents: ") || strings.Count(err.Error(), "agents: ") > 2 {
				t.Errorf("%s/%s: message = %q", kind, name, err)
			}
			if len(requestsFor(fake, "p")) != 1 {
				t.Errorf("%s/%s: parent invoked again", kind, name)
			}
		}
	}
}

func TestAgentToolOutputExtractorCancelled(t *testing.T) {
	errBoom := errors.New("boom")
	for name, policy := range policies {
		ctx, cancel := context.WithCancel(context.Background())
		p := extractingFamily(t, func(context.Context, agent.AgentToolOutputInput) (string, error) {
			cancel()
			return "", errBoom
		})
		fake := routedProvider(map[string][]faketest.Response{
			"p": {calls(atcall("1", "ask_c", "x")), text("never")},
			"c": {text("answer")},
		})
		res, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: policy})).Run(ctx, p, items.UserMessage("hi"))
		if res != nil || !errors.Is(err, context.Canceled) || errors.Is(err, errBoom) ||
			errors.Is(err, ErrAgentToolFailed) || errors.Is(err, agent.ErrAgentToolOutputFailed) {
			t.Fatalf("%s: res = %v, err = %v", name, res, err)
		}
		if len(requestsFor(fake, "p")) != 1 {
			t.Fatalf("%s: parent continued", name)
		}
		cancel()
	}
}

// --- 3.1 hooks, streams, concurrency ---

func TestAgentToolOutputExtractorHooksAndStream(t *testing.T) {
	var order []string
	p := extractingFamily(t, func(context.Context, agent.AgentToolOutputInput) (string, error) {
		order = append(order, "extract")
		return "done", nil
	})
	var hookResults []items.FunctionResult
	hooks := hooks.Hooks{OnToolEnd: func(_ context.Context, i hooks.ToolEndInfo) error {
		order = append(order, "end")
		if i.ToolType != tool.TypeAgent {
			t.Errorf("tool type = %v", i.ToolType)
		}
		hookResults = append(hookResults, i.Result)
		return nil
	}}
	script := func() []faketest.Stream {
		return []faketest.Stream{
			faketest.CallsStream(atcall("p1", "ask_c", "delegated")),
			{Response: faketest.TextResponse("child answer")},
			faketest.TextStream("parent", " done"),
		}
	}
	want := items.FunctionResult{CallID: "p1", Output: "done"}

	plain := faketest.NewStreaming(script()...)
	if _, err := mustRunner(t, WithProvider(plain), WithRunHooks(hooks)).Run(context.Background(), p, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	streamed := faketest.NewStreaming(script()...)
	s := mustStream(t, mustRunner(t, WithProvider(streamed), WithRunHooks(hooks)), p, "hi")
	evs := collect(s)
	if _, err := s.Result(); err != nil {
		t.Fatal(err)
	}
	assertOrder(t, evs, "agent:P", "item:tool_called:p1:agent", "item:tool_output:p1:agent",
		"raw:parent", "raw: done", "item:message_output_created:parent done", "finished:parent done")
	if got := itemEvents(evs)[1].ToolResult; got == nil || *got != want {
		t.Errorf("tool-output event = %+v", got)
	}
	if !reflect.DeepEqual(hookResults, []items.FunctionResult{want, want}) {
		t.Errorf("hook results = %+v", hookResults)
	}
	if !reflect.DeepEqual(order, []string{"extract", "end", "extract", "end"}) {
		t.Errorf("order = %v", order)
	}
	if !reflect.DeepEqual(plain.Requests(), streamed.Requests()) {
		t.Errorf("requests differ:\n plain    %+v\n streamed %+v", plain.Requests(), streamed.Requests())
	}
}

func TestAgentToolOutputExtractorConcurrentBatch(t *testing.T) {
	var stacks string
	c := mustAgent(t, "C", agent.WithModel("c"))
	extract := func(context.Context, agent.AgentToolOutputInput) (string, error) {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return "extracted", nil
	}
	p := mustAgent(t, "P", agent.WithModel("p"),
		agent.WithTools(strTool(t, "f1", "one", nil), strTool(t, "f2", "two", nil)),
		agent.WithAgentTools(mustAgentTool(t, c, agent.WithAgentToolName("ask_c"), agent.WithAgentToolOutputExtractor(extract))))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(call("1", "f1", `{}`), atcall("2", "ask_c", "x"), call("3", "f2", `{}`)), text("ok")},
		"c": {text("answer")},
	})
	var ended []string
	hooks := hooks.Hooks{OnToolEnd: func(_ context.Context, i hooks.ToolEndInfo) error {
		ended = append(ended, i.Call.ID+"="+i.Result.Output)
		return nil
	}}
	if _, err := runWith(t, fake, p, "hi", WithToolConcurrency(4), WithRunHooks(hooks)); err != nil {
		t.Fatal(err)
	}
	list := requestsFor(fake, "p")[1].Items
	var got []string
	for _, it := range list {
		if it.Kind == items.ItemToolResult {
			got = append(got, it.ToolResult.CallID+"="+it.ToolResult.Output)
		}
	}
	want := []string{`1="one"`, "2=extracted", `3="two"`}
	if !reflect.DeepEqual(got, want) || !reflect.DeepEqual(ended, want) {
		t.Fatalf("results = %v, hooks = %v", got, ended)
	}
	// The extractor runs on the Run's goroutine: the test's own, whose
	// stack contains this test function.
	if stacks == "" {
		t.Fatal("extractor did not run")
	}
	first := strings.SplitN(stacks, "\n\n", 2)[0]
	if !strings.Contains(first, "TestAgentToolOutputExtractorConcurrentBatch") {
		t.Errorf("extractor ran off the Run's goroutine:\n%s", first)
	}
	assertNoLeftoverGoroutines(t)
	buf := make([]byte, 1<<20)
	faketest.AssertNoSDKGoroutines(t, string(buf[:runtime.Stack(buf, true)]))
}
