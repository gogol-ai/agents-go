package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// hookLog records lifecycle callbacks as compact strings such as
// "R d0 a agent_start" (tag, depth, agent name, event, detail).
type hookLog struct {
	mu  sync.Mutex
	log []string
}

func (l *hookLog) add(tag string, e runinfo.ExecutionInfo, ev string, detail ...string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	s := fmt.Sprintf("%s d%d %s %s", tag, e.Depth, e.Agent.Name, ev)
	if len(detail) > 0 {
		s += " " + strings.Join(detail, " ")
	}
	l.log = append(l.log, s)
}

func (l *hookLog) entries() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.log...)
}

// hooks returns a hooks.Hooks recording every event under tag.
func (l *hookLog) hooks(tag string) hooks.Hooks {
	return hooks.Hooks{
		OnAgentStart: func(_ context.Context, i hooks.AgentStartInfo) error {
			l.add(tag, i.ExecutionInfo, "agent_start")
			return nil
		},
		OnAgentEnd: func(_ context.Context, i hooks.AgentEndInfo) error {
			l.add(tag, i.ExecutionInfo, "agent_end", i.Output)
			return nil
		},
		OnLLMStart: func(_ context.Context, i hooks.LLMStartInfo) error {
			l.add(tag, i.ExecutionInfo, "llm_start")
			return nil
		},
		OnLLMEnd: func(_ context.Context, i hooks.LLMEndInfo) error {
			l.add(tag, i.ExecutionInfo, "llm_end")
			return nil
		},
		OnToolStart: func(_ context.Context, i hooks.ToolStartInfo) error {
			l.add(tag, i.ExecutionInfo, "tool_start", i.Call.Name, string(i.ToolType))
			return nil
		},
		OnToolEnd: func(_ context.Context, i hooks.ToolEndInfo) error {
			d := []string{i.Call.Name, string(i.ToolType), i.Result.Output}
			if i.Result.IsError {
				d = append(d, "error")
			}
			l.add(tag, i.ExecutionInfo, "tool_end", d...)
			return nil
		},
		OnHandoff: func(_ context.Context, i hooks.HandoffInfo) error {
			l.add(tag, i.ExecutionInfo, "handoff", i.From.Name+"->"+i.To.Name)
			return nil
		},
	}
}

func wantLog(t *testing.T, got []string, want ...string) {
	t.Helper()
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Fatalf("hook log:\n got:\n  %s\n want:\n  %s", strings.Join(got, "\n  "), strings.Join(want, "\n  "))
	}
}

// strTool returns a function tool that answers out, or fails with err.
func strTool(t *testing.T, name, out string, err error) *tool.Function {
	t.Helper()
	fnTool, e := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) {
			if err != nil {
				return "", err
			}
			return out, nil
		})
	if e != nil {
		t.Fatal(e)
	}
	return fnTool
}

func wantHookError(t *testing.T, err error, hook hooks.Name, ag runinfo.AgentID) *hooks.Error {
	t.Helper()
	var he *hooks.Error
	if !errors.As(err, &he) || he.Hook != hook || he.AgentID != ag || !errors.Is(err, hooks.ErrFailed) {
		t.Fatalf("want %s hook error on %s, got %v", hook, ag, err)
	}
	return he
}

var errHookTest = errors.New("hook test failure")

// --- 1.1 errors ---

func TestHookErrorContract(t *testing.T) {
	e := &hooks.Error{Hook: hooks.ToolStart, AgentID: "a1", Err: errHookTest}
	if !errors.Is(e, hooks.ErrFailed) || !errors.Is(e, errHookTest) {
		t.Fatalf("error does not match its sentinels: %v", e)
	}
	var he *hooks.Error
	if !errors.As(fmt.Errorf("wrapped: %w", e), &he) || he.Hook != hooks.ToolStart || he.AgentID != "a1" {
		t.Fatal("errors.As does not extract fields")
	}
	for _, s := range []error{tool.ErrExecution, ErrAgentToolFailed, guardrail.ErrFailed, ErrMaxTurnsExceeded} {
		if errors.Is(e, s) {
			t.Fatalf("hook error matches %v", s)
		}
	}
	p := &hooks.Error{Hook: hooks.LLMEnd, AgentID: "a1"}
	if !errors.Is(p, hooks.ErrFailed) || !strings.Contains(p.Error(), "panicked") || !strings.Contains(p.Error(), "llm_end") {
		t.Fatalf("panic error: %v", p)
	}
}

// --- 1.2 clones ---

func TestCloneModelRequestIsDeep(t *testing.T) {
	orig := model.Request{
		Model: "m",
		Items: []items.Item{{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{"a":1}`)}}},
		Tools: []model.ToolDefinition{{Name: "t", Parameters: json.RawMessage(`{"type":"object"}`),
			Native: &model.NativeForm{Provider: "p", Type: "n", Config: json.RawMessage(`{"k":1}`)}}},
		Output: &model.OutputSchema{Name: "o", Schema: json.RawMessage(`{"type":"object"}`)},
	}
	c := cloneModelRequest(orig)
	c.Items[0].ToolCall.Arguments[1] = 'X'
	c.Items[0].ToolCall.Name = "x"
	c.Tools[0].Parameters[1] = 'X'
	c.Tools[0].Name = "x"
	c.Tools[0].Native.Config[1] = 'X'
	c.Tools[0].Native.Type = "x"
	c.Output.Schema[1] = 'X'
	c.Output.Name = "x"
	if string(orig.Items[0].ToolCall.Arguments) != `{"a":1}` || orig.Items[0].ToolCall.Name != "t" ||
		string(orig.Tools[0].Parameters) != `{"type":"object"}` || orig.Tools[0].Name != "t" ||
		string(orig.Output.Schema) != `{"type":"object"}` || orig.Output.Name != "o" ||
		string(orig.Tools[0].Native.Config) != `{"k":1}` || orig.Tools[0].Native.Type != "n" {
		t.Fatalf("clone shares memory with the original: %+v", orig)
	}
}

func TestCloneModelResponseIsDeep(t *testing.T) {
	text := "hi"
	orig := model.Response{ID: "r", Output: []model.Output{
		{Kind: model.OutputText, Text: &text},
		{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{}`)}},
		{Kind: "x", Payload: json.RawMessage(`[1]`)},
	}}
	c := cloneModelResponse(orig)
	*c.Output[0].Text = "changed"
	c.Output[1].ToolCall.Arguments[0] = 'X'
	c.Output[2].Payload[1] = '9'
	c.Output[0].Kind = "y"
	if text != "hi" || string(orig.Output[1].ToolCall.Arguments) != `{}` || string(orig.Output[2].Payload) != `[1]` ||
		orig.Output[0].Kind != model.OutputText {
		t.Fatal("clone shares memory with the original")
	}
}

// --- 1.3 dispatcher ---

func TestDispatchOrderAndFailure(t *testing.T) {
	var got []string
	mk := func(name string, err error) hooks.Hooks {
		return hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error {
			got = append(got, name)
			return err
		}}
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHooks(mk("A1", nil), mk("A2", nil)))
	s := newRunState(a, "hi")
	s.runHooks = []hooks.Hooks{mk("R1", nil), {}, mk("R2", nil)}
	if err := s.fireAgentStart(context.Background()); err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, ",") != "R1,R2,A1,A2" {
		t.Fatalf("order = %v", got)
	}

	got = nil
	s.runHooks = []hooks.Hooks{mk("R1", errHookTest), mk("R2", nil)}
	err := s.fireAgentStart(context.Background())
	he := wantHookError(t, err, hooks.AgentStart, a.ID())
	if he.Err != errHookTest || strings.Join(got, ",") != "R1" {
		t.Fatalf("err = %v, called = %v", err, got)
	}
}

func TestDispatchRecoversPanic(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHooks(hooks.Hooks{OnLLMEnd: func(context.Context, hooks.LLMEndInfo) error {
		panic("secret panic value")
	}}))
	s := newRunState(a, "hi")
	err := s.fireLLMEnd(context.Background(), faketest.TextResponse("x"))
	he := wantHookError(t, err, hooks.LLMEnd, a.ID())
	if he.Err != nil || strings.Contains(err.Error(), "secret") {
		t.Fatalf("panic leaked: %v", err)
	}
}

func TestDispatchCancellationWins(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	called := false
	a := mustAgent(t, "a", agent.WithModel("m"))
	s := newRunState(a, "hi")
	s.runHooks = []hooks.Hooks{
		{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { cancel(); return errHookTest }},
		{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { called = true; return nil }},
	}
	err := s.fireAgentStart(ctx)
	if !errors.Is(err, context.Canceled) || errors.Is(err, hooks.ErrFailed) || called {
		t.Fatalf("err = %v, second called = %v", err, called)
	}
}

func TestDispatchFastPathAllocatesNothing(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHooks(hooks.Hooks{OnToolEnd: func(context.Context, hooks.ToolEndInfo) error { return nil }}))
	s := newRunState(a, "hi")
	s.runHooks = []hooks.Hooks{{OnAgentEnd: func(context.Context, hooks.AgentEndInfo) error { return nil }}}
	req := s.modelRequest("")
	resp := faketest.TextResponse("x")
	ctx := context.Background()
	allocs := testing.AllocsPerRun(100, func() {
		_ = s.fireLLMStart(ctx, req)
		_ = s.fireLLMEnd(ctx, resp)
		_ = s.fireToolStart(ctx, items.FunctionCall{ID: "c", Name: "t"}, tool.TypeFunction)
		_ = s.fireAgentStart(ctx)
		_ = s.fireHandoff(ctx, a, items.FunctionCall{ID: "c", Name: "t"})
	})
	if allocs != 0 {
		t.Fatalf("events without callbacks allocated %v times", allocs)
	}
}

// --- 2.1 / 2.2 registration ---

func TestWithRunHooksOrderAndCopy(t *testing.T) {
	var got []string
	mk := func(name string) hooks.Hooks {
		return hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { got = append(got, name); return nil }}
	}
	h3 := mk("3")
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})),
		WithRunHooks(mk("1"), hooks.Hooks{}, mk("2")), WithRunHooks(h3))
	h3.OnAgentStart = func(context.Context, hooks.AgentStartInfo) error { got = append(got, "mutated"); return nil }
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, ",") != "1,2,3" {
		t.Fatalf("order = %v", got)
	}
}

func TestWithAgentHooksOrderAndCopy(t *testing.T) {
	var got []string
	mk := func(name string) hooks.Hooks {
		return hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { got = append(got, name); return nil }}
	}
	h2 := mk("2")
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHooks(mk("1")), agent.WithHooks(hooks.Hooks{}, h2))
	h2.OnAgentStart = nil
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if strings.Join(got, ",") != "1,2" {
		t.Fatalf("order = %v", got)
	}
	empty := mustAgent(t, "e", agent.WithModel("m"), agent.WithHooks(hooks.Hooks{}))
	if sets := slices.Collect(agentimpl.Hooks(empty)); len(sets) != 1 || sets[0].OnAgentStart != nil {
		t.Fatal("empty hook set not kept as a no-op")
	}
}

// --- 3.1 Agent start / end ---

func TestAgentStartOncePerActivation(t *testing.T) {
	var l hookLog
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("c1", "t", `{}`))},
		faketest.Response{Response: faketest.CallsResponse(call("c2", "t", `{}`))},
		faketest.Response{Response: faketest.TextResponse("done")},
	)
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "r", nil)), agent.WithInputGuardrails(passInput(t, "g", nil)))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(l.hooks("R")))
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	wantLog(t, l.entries(),
		"R d0 a agent_start",
		"R d0 a llm_start", "R d0 a llm_end",
		`R d0 a tool_start t function`, `R d0 a tool_end t function "r"`,
		"R d0 a llm_start", "R d0 a llm_end",
		`R d0 a tool_start t function`, `R d0 a tool_end t function "r"`,
		"R d0 a llm_start", "R d0 a llm_end",
		"R d0 a agent_end done",
	)
	if res.Turns != 3 || res.RootTurns != 3 {
		t.Fatalf("turns = %d/%d", res.Turns, res.RootTurns)
	}
}

func TestBlockedInputFiresNothing(t *testing.T) {
	var l hookLog
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(tripInput(t, "g", nil)))
	r := mustRunner(t, WithProvider(faketest.New()), WithRunHooks(l.hooks("R")))
	_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	_ = wantTripwire(t, err, guardrail.KindInput, "g", a.ID())
	if len(l.entries()) != 0 {
		t.Fatalf("hooks fired: %v", l.entries())
	}
}

func TestAgentEndStructuredValue(t *testing.T) {
	var got hooks.AgentEndInfo
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(mustWeatherOut(t)), agent.WithHooks(hooks.Hooks{
		OnAgentEnd: func(_ context.Context, i hooks.AgentEndInfo) error { got = i; return nil },
	}))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse(`{"city":"Oslo","temp_c":3}`)})))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got.Output != `{"city":"Oslo","temp_c":3}` || got.Agent != a.Info() {
		t.Fatalf("info = %+v", got)
	}
	if v, ok := got.Value.(forecast); !ok || v.City != "Oslo" || v.TempC != 3 {
		t.Fatalf("value = %#v", got.Value)
	}
}

// TestAgentEndValueIsIndependent checks that a callback changing the decoded
// value, through a pointer or a map, affects neither later callbacks nor the
// result.
func TestAgentEndValueIsIndependent(t *testing.T) {
	ptrOut, err := output.TypeOf[*forecast](json.RawMessage(weatherOutSchema))
	if err != nil {
		t.Fatal(err)
	}
	const answer = `{"city":"Oslo","temp_c":3,"tags":{"sky":"clear"}}`
	cases := map[string]struct {
		out    *output.Type
		mutate func(t *testing.T, v any)
		check  func(v any) bool
	}{
		"pointer": {
			out: ptrOut,
			mutate: func(t *testing.T, v any) {
				f, ok := v.(*forecast)
				if !ok {
					t.Fatalf("value = %#v", v)
				}
				f.City = "MUTATED"
				f.Tags["sky"] = "MUTATED"
			},
			check: func(v any) bool {
				f, ok := v.(*forecast)
				return ok && f.City == "Oslo" && f.Tags["sky"] == "clear"
			},
		},
		"map in value": {
			out: mustWeatherOut(t),
			mutate: func(t *testing.T, v any) {
				f, ok := v.(forecast)
				if !ok {
					t.Fatalf("value = %#v", v)
				}
				f.Tags["sky"] = "MUTATED"
			},
			check: func(v any) bool {
				f, ok := v.(forecast)
				return ok && f.City == "Oslo" && f.Tags["sky"] == "clear"
			},
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var agentSaw any
			a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(tc.out), agent.WithHooks(hooks.Hooks{
				OnAgentEnd: func(_ context.Context, i hooks.AgentEndInfo) error { agentSaw = i.Value; return nil },
			}))
			r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse(answer)})),
				WithRunHooks(hooks.Hooks{OnAgentEnd: func(_ context.Context, i hooks.AgentEndInfo) error {
					tc.mutate(t, i.Value)
					return nil
				}}))
			res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
			if err != nil {
				t.Fatal(err)
			}
			if !tc.check(agentSaw) {
				t.Errorf("agent callback saw the runner callback's change: %#v", agentSaw)
			}
			if !tc.check(res.FinalOutputValue) {
				t.Errorf("callback change reached the result: %#v", res.FinalOutputValue)
			}
		})
	}
}

func TestAgentEndAbsentOnRejectedAnswer(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []agent.Option
		text string
		want error
	}{
		{"output tripwire", []agent.Option{agent.WithOutputGuardrails(outputGuard(t, "og", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
			return guardrail.Result{TripwireTriggered: true}, nil
		}))}, "x", guardrail.ErrOutputTripwire},
		{"invalid structured", []agent.Option{agent.WithOutputType(mustWeatherOut(t))}, "not json", output.ErrInvalidFinal},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var l hookLog
			a := mustAgent(t, "a", append([]agent.Option{agent.WithModel("m")}, tc.opts...)...)
			r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse(tc.text)})), WithRunHooks(l.hooks("R")))
			if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, tc.want) {
				t.Fatalf("err = %v", err)
			}
			wantLog(t, l.entries(), "R d0 a agent_start", "R d0 a llm_start", "R d0 a llm_end")
		})
	}
}

func TestAgentEndErrorRecordsNoFinalItem(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("done")})),
		WithRunHooks(hooks.Hooks{OnAgentEnd: func(context.Context, hooks.AgentEndInfo) error { return errHookTest }}))
	s, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for _, ev := range collect(s) {
		if ie, ok := ev.(ItemEvent); ok && ie.Name == ItemEventMessageOutput {
			t.Fatalf("final item emitted: %+v", ie)
		}
	}
	res, err := s.Result()
	if res != nil || !errors.Is(err, errHookTest) {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	_ = wantHookError(t, err, hooks.AgentEnd, a.ID())
}

// --- 3.2 model invocation hooks ---

func TestLLMStartMutationHasNoEffect(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInstructions("inst"), agent.WithTools(mustTool(t, "t")))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks.Hooks{
		OnLLMStart: func(_ context.Context, i hooks.LLMStartInfo) error {
			i.Request.Items[0].Text = "mutated"
			i.Request.Tools[0].Parameters[0] = 'X'
			i.Request.Model = "other"
			return nil
		},
		OnLLMEnd: func(_ context.Context, i hooks.LLMEndInfo) error {
			*i.Response.Output[0].Text = "mutated"
			return nil
		},
	}))
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	req := fake.Requests()[0]
	if req.Items[0].Text != "hi" || req.Model != "m" || req.Tools[0].Parameters[0] != '{' || res.FinalOutput != "ok" {
		t.Fatalf("hook mutation reached the Run: %+v, %q", req, res.FinalOutput)
	}
}

func TestLLMEndAbsentOnProviderError(t *testing.T) {
	var l hookLog
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Err: errors.New("boom")})), WithRunHooks(l.hooks("R")))
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err == nil {
		t.Fatal("want error")
	}
	wantLog(t, l.entries(), "R d0 a agent_start", "R d0 a llm_start")
}

func TestLLMStartAbsentWhenTurnRefused(t *testing.T) {
	var l hookLog
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "t", `{}`))})
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "r", nil)))
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(1), WithRunHooks(l.hooks("R")))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); !errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("err = %v", err)
	}
	n := 0
	for _, e := range l.entries() {
		if strings.HasSuffix(e, "llm_start") {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("llm_start fired %d times: %v", n, l.entries())
	}
}

func TestLLMStartErrorSkipsProvider(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	a := mustAgent(t, "a", agent.WithModel("m"))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { return errHookTest }}))
	_, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	_ = wantHookError(t, err, hooks.LLMStart, a.ID())
	if fake.Calls() != 0 {
		t.Fatalf("provider called %d times", fake.Calls())
	}
}

func TestModelHooksDoNotOverlapParallelGuardrail(t *testing.T) {
	var (
		mu      sync.Mutex
		running bool
		overlap []string
	)
	release := make(chan struct{})
	g := inputGuard(t, "pg", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		mu.Lock()
		running = true
		mu.Unlock()
		<-release
		mu.Lock()
		running = false
		mu.Unlock()
		return guardrail.Result{}, nil
	}, guardrail.WithParallel())
	check := func(name string) {
		mu.Lock()
		defer mu.Unlock()
		if running {
			overlap = append(overlap, name)
		}
	}
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		close(release)
		return faketest.TextResponse("ok"), nil
	})
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { check("agent_start"); return nil },
		OnLLMStart:   func(context.Context, hooks.LLMStartInfo) error { check("llm_start"); return nil },
		OnLLMEnd:     func(context.Context, hooks.LLMEndInfo) error { check("llm_end"); return nil },
		OnAgentEnd:   func(context.Context, hooks.AgentEndInfo) error { check("agent_end"); return nil },
	}))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if len(overlap) > 0 {
		t.Fatalf("hooks ran while the guardrail goroutine was alive: %v", overlap)
	}
}

// --- 3.3 tool hooks ---

func TestToolHookOrder(t *testing.T) {
	var l hookLog
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("c1", "x", `{}`), call("c2", "y", `{}`))},
		faketest.Response{Response: faketest.TextResponse("done")},
	)
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "x", "rx", nil), strTool(t, "y", "ry", nil)))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks.Hooks{
		OnToolStart: l.hooks("R").OnToolStart,
		OnToolEnd:   l.hooks("R").OnToolEnd,
	}))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	wantLog(t, l.entries(),
		`R d0 a tool_start x function`, `R d0 a tool_end x function "rx"`,
		`R d0 a tool_start y function`, `R d0 a tool_end y function "ry"`)
}

func TestRejectedBatchFiresNoToolHooks(t *testing.T) {
	for name, calls := range map[string][]items.FunctionCall{
		"unknown tool": {call("c1", "x", `{}`), call("c2", "nope", `{}`)},
		"invalid args": {call("c1", "x", `{}`), call("c2", "x", `[]`)},
	} {
		t.Run(name, func(t *testing.T) {
			var l hookLog
			fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(calls...)})
			a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "x", "rx", nil)))
			r := mustRunner(t, WithProvider(fake), WithRunHooks(l.hooks("R")))
			if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err == nil {
				t.Fatal("want error")
			}
			for _, e := range l.entries() {
				if strings.Contains(e, "tool_") {
					t.Fatalf("tool hook fired: %v", l.entries())
				}
			}
		})
	}
}

func TestToolEndWithFailurePolicies(t *testing.T) {
	failing := strTool(t, "x", "", errors.New("handler failed"))
	t.Run("as result", func(t *testing.T) {
		var l hookLog
		fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "x", `{}`))}, faketest.Response{Response: faketest.TextResponse("done")})
		r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}), WithRunHooks(l.hooks("R")))
		if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(failing)), items.UserMessage("hi")); err != nil {
			t.Fatal(err)
		}
		wantLog(t, l.entries()[3:5], `R d0 a tool_start x function`, `R d0 a tool_end x function `+toolErrorOutput+` error`)
	})
	t.Run("abort", func(t *testing.T) {
		var l hookLog
		fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "x", `{}`))})
		r := mustRunner(t, WithProvider(fake), WithRunHooks(l.hooks("R")))
		if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(failing)), items.UserMessage("hi")); !errors.Is(err, tool.ErrExecution) {
			t.Fatalf("err = %v", err)
		}
		wantLog(t, l.entries(), "R d0 a agent_start", "R d0 a llm_start", "R d0 a llm_end", `R d0 a tool_start x function`)
	})
}

func TestToolStartErrorSkipsHandler(t *testing.T) {
	called := false
	fnTool, err := tool.FunctionOf("x", "d", json.RawMessage(`{"type":"object"}`), func(context.Context, map[string]any) (string, error) {
		called = true
		return "r", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "x", `{}`))})),
		WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}),
		WithRunHooks(hooks.Hooks{OnToolStart: func(context.Context, hooks.ToolStartInfo) error { return errHookTest }}))
	_, err = r.Run(context.Background(), a, items.UserMessage("hi"))
	_ = wantHookError(t, err, hooks.ToolStart, a.ID())
	if !errors.Is(err, errHookTest) || called {
		t.Fatalf("err = %v, handler called = %v", err, called)
	}
}

// --- 3.4 handoff hook ---

func TestHandoffHookOrderAndReactivation(t *testing.T) {
	var l hookLog
	aRef := agent.NewRef("a")
	b := mustAgent(t, "b", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(aRef)), agent.WithHooks(l.hooks("B")))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithRef(aRef), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithHooks(l.hooks("A")))
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("h1", "transfer_to_b", `{}`))},
		faketest.Response{Response: faketest.CallsResponse(call("h2", "transfer_to_a", `{}`))},
		faketest.Response{Response: faketest.TextResponse("done")},
	)
	r := mustRunner(t, WithProvider(fake), WithRunHooks(l.hooks("R")))
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	wantLog(t, l.entries(),
		"R d0 a agent_start", "A d0 a agent_start",
		"R d0 a llm_start", "A d0 a llm_start", "R d0 a llm_end", "A d0 a llm_end",
		"R d0 b handoff a->b", "B d0 b handoff a->b",
		"R d0 b agent_start", "B d0 b agent_start",
		"R d0 b llm_start", "B d0 b llm_start", "R d0 b llm_end", "B d0 b llm_end",
		"R d0 a handoff b->a", "A d0 a handoff b->a",
		"R d0 a agent_start", "A d0 a agent_start",
		"R d0 a llm_start", "A d0 a llm_start", "R d0 a llm_end", "A d0 a llm_end",
		"R d0 a agent_end done", "A d0 a agent_end done",
	)
	if res.LastAgent != a {
		t.Fatal("wrong last agent")
	}
}

func TestAgentHooksScopedToTheirAgent(t *testing.T) {
	var l hookLog
	b := mustAgent(t, "b", agent.WithModel("m"))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithHooks(l.hooks("A")))
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("h1", "transfer_to_b", `{}`))},
		faketest.Response{Response: faketest.TextResponse("done")},
	)
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	wantLog(t, l.entries(), "A d0 a agent_start", "A d0 a llm_start", "A d0 a llm_end")
}

// --- 3.5 nested executions ---

func TestNestedHookOrderAndDepth(t *testing.T) {
	var (
		l       hookLog
		parents []string
	)
	inner := mustAgent(t, "inner", agent.WithModel("m"))
	mid := mustAgent(t, "mid", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, inner)))
	root := mustAgent(t, "root", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, mid)))
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(atcall("c1", "mid", "task"))},
		faketest.Response{Response: faketest.CallsResponse(atcall("c2", "inner", "sub"))},
		faketest.Response{Response: faketest.TextResponse("i")},
		faketest.Response{Response: faketest.TextResponse("m")},
		faketest.Response{Response: faketest.TextResponse("r")},
	)
	h := l.hooks("R")
	start := h.OnAgentStart
	h.OnAgentStart = func(ctx context.Context, i hooks.AgentStartInfo) error {
		parents = append(parents, i.ParentCallID)
		return start(ctx, i)
	}
	r := mustRunner(t, WithProvider(fake), WithRunHooks(h))
	if _, err := r.Run(context.Background(), root, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	wantLog(t, l.entries(),
		"R d0 root agent_start", "R d0 root llm_start", "R d0 root llm_end",
		"R d0 root tool_start mid agent",
		"R d1 mid agent_start", "R d1 mid llm_start", "R d1 mid llm_end",
		"R d1 mid tool_start inner agent",
		"R d2 inner agent_start", "R d2 inner llm_start", "R d2 inner llm_end", "R d2 inner agent_end i",
		`R d1 mid tool_end inner agent "i"`,
		"R d1 mid llm_start", "R d1 mid llm_end", "R d1 mid agent_end m",
		`R d0 root tool_end mid agent "m"`,
		"R d0 root llm_start", "R d0 root llm_end", "R d0 root agent_end r",
	)
	if strings.Join(parents, ",") != ",c1,c2" {
		t.Fatalf("parent call IDs = %q", parents)
	}
}

func TestNestedHookFailureIsFatal(t *testing.T) {
	inner := mustAgent(t, "inner", agent.WithModel("m"), agent.WithHooks(hooks.Hooks{
		OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { return errHookTest },
	}))
	root := mustAgent(t, "root", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, inner)))
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(atcall("c1", "inner", "task"))},
		faketest.Response{Response: faketest.TextResponse("unreachable")},
	)
	r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	res, err := r.Run(context.Background(), root, items.UserMessage("hi"))
	if res != nil {
		t.Fatal("got a result")
	}
	_ = wantHookError(t, err, hooks.LLMStart, inner.ID())
	if errors.Is(err, ErrAgentToolFailed) || fake.Calls() != 1 {
		t.Fatalf("err = %v, calls = %d", err, fake.Calls())
	}
}

// --- 4.1 parity across entry points ---

func TestHooksParityAcrossEntryPoints(t *testing.T) {
	script := func() []faketest.Stream {
		return []faketest.Stream{
			faketest.CallsStream(call("c1", "t", `{}`)),
			faketest.TextStream("do", "ne"),
		}
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "r", nil)))
	var logs [][]string
	for _, mode := range []string{"run", "stream", "session", "stream-session"} {
		var l hookLog
		r := mustRunner(t, WithProvider(faketest.NewStreaming(script()...)), WithRunHooks(l.hooks("R")))
		ctx := context.Background()
		var err error
		switch mode {
		case "run":
			_, err = r.Run(ctx, a, items.UserMessage("hi"))
		case "session":
			_, err = r.Run(ctx, a, items.UserMessage("hi"), WithSession(session.NewMemory()))
		case "stream", "stream-session":
			var s *RunStream
			if mode == "stream" {
				s, err = r.RunStreamed(ctx, a, items.UserMessage("hi"))
			} else {
				s, err = r.RunStreamed(ctx, a, items.UserMessage("hi"), WithSession(session.NewMemory()))
			}
			if err == nil {
				collect(s)
				_, err = s.Result()
			}
		}
		if err != nil {
			t.Fatalf("%s: %v", mode, err)
		}
		logs = append(logs, l.entries())
	}
	for i := 1; i < len(logs); i++ {
		wantLog(t, logs[i], logs[0]...)
	}
}

func TestHookFailureLeavesSessionUnchanged(t *testing.T) {
	sess := session.NewMemory()
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("done")})),
		WithRunHooks(hooks.Hooks{OnAgentEnd: func(context.Context, hooks.AgentEndInfo) error { return errHookTest }}))
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"), WithSession(sess)); !errors.Is(err, hooks.ErrFailed) {
		t.Fatalf("err = %v", err)
	}
	h, err := sess.Load(context.Background())
	if err != nil || len(h.Items) != 0 {
		t.Fatalf("session changed: %v, %v", h.Items, err)
	}
}

// TestSessionHistoryFiresNoHooks checks that history loaded from a Session,
// including earlier tool calls, produces no callbacks.
func TestSessionHistoryFiresNoHooks(t *testing.T) {
	sess := session.NewMemory()
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "r", nil)))
	fake := faketest.New(
		faketest.Response{Response: faketest.CallsResponse(call("c1", "t", `{}`))},
		faketest.Response{Response: faketest.TextResponse("one")},
		faketest.Response{Response: faketest.TextResponse("two")})
	var first hookLog
	r := mustRunner(t, WithProvider(fake), WithRunHooks(first.hooks("R")))
	if _, err := r.Run(context.Background(), a, items.UserMessage("first"), WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	if n := len(first.entries()); n != 8 {
		t.Fatalf("first run logged %d events, want 8:\n%s", n, strings.Join(first.entries(), "\n"))
	}
	var second hookLog
	r = mustRunner(t, WithProvider(fake), WithRunHooks(second.hooks("R")))
	if _, err := r.Run(context.Background(), a, items.UserMessage("second"), WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	wantLog(t, second.entries(),
		"R d0 a agent_start",
		"R d0 a llm_start",
		"R d0 a llm_end",
		"R d0 a agent_end two")
}

func TestNoHooksAfterConsumerStops(t *testing.T) {
	var l hookLog
	fake := faketest.NewStreaming(faketest.CallsStream(call("c1", "t", `{}`)), faketest.TextStream("done"))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "r", nil)))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(l.hooks("R")))
	s, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for ev := range s.Events() {
		if ie, ok := ev.(ItemEvent); ok && ie.Name == ItemEventToolCalled {
			break
		}
	}
	for _, e := range l.entries() {
		if strings.Contains(e, "tool_") || strings.Contains(e, "agent_end") {
			t.Fatalf("hook fired after the consumer stopped: %v", l.entries())
		}
	}
}

// --- 4.2 budgets and goroutines ---

func TestHooksDoNotChangeBudgets(t *testing.T) {
	inner := mustAgent(t, "inner", agent.WithModel("m"))
	root := mustAgent(t, "root", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, inner)))
	script := func() *faketest.Provider {
		return faketest.New(
			faketest.Response{Response: faketest.CallsResponse(atcall("c1", "inner", "task"))},
			faketest.Response{Response: faketest.TextResponse("i")},
			faketest.Response{Response: faketest.TextResponse("r")},
		)
	}
	var l hookLog
	plain, err := mustRunner(t, WithProvider(script())).Run(context.Background(), root, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	hooked, err := mustRunner(t, WithProvider(script()), WithRunHooks(l.hooks("R"))).Run(context.Background(), root, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if plain.Turns != hooked.Turns || plain.RootTurns != hooked.RootTurns || plain.FinalOutput != hooked.FinalOutput {
		t.Fatalf("plain %d/%d, hooked %d/%d", plain.Turns, plain.RootTurns, hooked.Turns, hooked.RootTurns)
	}
}

func TestHooksStartNoGoroutines(t *testing.T) {
	var (
		l      hookLog
		stacks []string
	)
	snap := func() {
		buf := make([]byte, 1<<20)
		stacks = append(stacks, string(buf[:runtime.Stack(buf, true)]))
	}
	h := l.hooks("R")
	h.OnToolStart = func(context.Context, hooks.ToolStartInfo) error { snap(); return nil }
	h.OnLLMEnd = func(context.Context, hooks.LLMEndInfo) error { snap(); return nil }
	fake := faketest.New(faketest.Response{Response: faketest.CallsResponse(call("c1", "t", `{}`))}, faketest.Response{Response: faketest.TextResponse("ok")})
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(strTool(t, "t", "r", nil)), agent.WithHooks(l.hooks("A")))
	if _, err := mustRunner(t, WithProvider(fake), WithRunHooks(h)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if len(stacks) == 0 {
		t.Fatal("no snapshots")
	}
	for _, s := range stacks {
		faketest.AssertNoSDKGoroutines(t, s)
	}
}
