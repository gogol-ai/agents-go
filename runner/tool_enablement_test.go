package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// gatedTool returns a function tool answering out, with the given options.
func gatedTool(t *testing.T, name, out string, opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return out, nil }, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func enabledIf(v bool) tool.IsEnabledFunc {
	return func(context.Context, tool.IsEnabledInput) (bool, error) { return v, nil }
}

// enableLog records each call of the functions it builds.
type enableLog struct{ calls []string }

func (l *enableLog) fn(v bool) tool.IsEnabledFunc {
	return func(_ context.Context, in tool.IsEnabledInput) (bool, error) {
		l.calls = append(l.calls, fmt.Sprintf("%s/%s@%d", in.Agent.Name, in.Name, in.Depth))
		return v, nil
	}
}

func toolLists(reqs []model.Request) string {
	out := make([]string, len(reqs))
	for i, r := range reqs {
		out[i] = fmt.Sprint(toolNames(r.Tools))
	}
	return strings.Join(out, " ")
}

// --- 1.1 / 1.2 configuration ---

func TestIsEnabledConfiguration(t *testing.T) {
	fn := enabledIf(true)
	schema := json.RawMessage(`{"type":"object"}`)
	handler := func(context.Context, map[string]any) (string, error) { return "", nil }
	target := mustAgent(t, "T", agent.WithModel("m"))

	t.Run("function tool", func(t *testing.T) {
		cases := map[string]struct {
			opts []tool.Option
			ok   bool
		}{
			"none":     {nil, true},
			"function": {[]tool.Option{tool.WithIsEnabled(fn)}, true},
			"nil fn":   {[]tool.Option{tool.WithIsEnabled(nil)}, false},
			"twice":    {[]tool.Option{tool.WithIsEnabled(fn), tool.WithIsEnabled(fn)}, false},
			"nil opt":  {[]tool.Option{nil}, false},
		}
		for name, c := range cases {
			fnTool, err := tool.FunctionOf("x", "d", schema, handler, c.opts...)
			if c.ok != (err == nil) || (!c.ok && (!errors.Is(err, tool.ErrInvalidTool) || fnTool != nil)) {
				t.Errorf("%s: tool=%v err=%v", name, fnTool, err)
			}
		}
		type in struct {
			Q string `json:"q"`
		}
		if _, err := tool.FunctionFor("y", "d", func(context.Context, in) (string, error) { return "", nil }, tool.WithIsEnabled(nil)); !errors.Is(err, tool.ErrInvalidTool) {
			t.Errorf("FunctionToolFor nil fn: %v", err)
		}
	})
	t.Run("agent tool", func(t *testing.T) {
		for name, opts := range map[string][]agent.AgentToolOption{
			"nil fn": {agent.WithAgentToolIsEnabled(nil)},
			"twice":  {agent.WithAgentToolIsEnabled(fn), agent.WithAgentToolIsEnabled(fn)},
		} {
			if at, err := agent.NewAgentTool(target, opts...); !errors.Is(err, agent.ErrInvalidAgentTool) || at != nil {
				t.Errorf("%s: tool=%v err=%v", name, at, err)
			}
		}
		if _, err := agent.NewAgentTool(target, agent.WithAgentToolIsEnabled(fn)); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("handoff", func(t *testing.T) {
		for name, h := range map[string]*agent.Handoff{
			"nil fn": agent.HandoffTo(target, agent.WithHandoffIsEnabled(nil)),
			"twice":  agent.HandoffTo(target, agent.WithHandoffIsEnabled(fn), agent.WithHandoffIsEnabled(fn)),
		} {
			if a, err := agent.New("A", agent.WithModel("m"), agent.WithHandoffs(h)); !errors.Is(err, agent.ErrInvalid) || a != nil {
				t.Errorf("%s: agent=%v err=%v", name, a, err)
			}
		}
		if _, err := agent.New("A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(target, agent.WithHandoffIsEnabled(fn)))); err != nil {
			t.Fatal(err)
		}
	})
}

// --- 1.3 error contract ---

var errEnableTest = errors.New("flag service down")

func TestIsEnabledErrorContract(t *testing.T) {
	e := &IsEnabledError{AgentID: "a1", Name: "search", Err: errEnableTest}
	if !errors.Is(e, ErrIsEnabledFailed) || !errors.Is(e, errEnableTest) {
		t.Fatalf("error does not match its sentinels: %v", e)
	}
	var ie *IsEnabledError
	if !errors.As(fmt.Errorf("wrapped: %w", e), &ie) || ie.AgentID != "a1" || ie.Name != "search" {
		t.Fatal("errors.As does not extract fields")
	}
	if !strings.Contains(e.Error(), `"search"`) {
		t.Fatalf("message lacks the operation: %v", e)
	}
	for _, s := range []error{hooks.ErrFailed, tool.ErrExecution, ErrToolNotFound, agent.ErrInstructionsFailed, model.ErrInvalidResponse, agent.ErrToolUseBehavior} {
		if errors.Is(e, s) {
			t.Fatalf("enablement error matches %v", s)
		}
	}
	p := &IsEnabledError{AgentID: "a1", Name: "x"}
	if !errors.Is(p, ErrIsEnabledFailed) || !strings.Contains(p.Error(), "panicked") {
		t.Fatalf("panic error = %v", p)
	}
}

// --- 2.1 evaluation and requests ---

func TestIsEnabledFiltersRequest(t *testing.T) {
	var log enableLog
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(
		gatedTool(t, "a", "A", tool.WithIsEnabled(log.fn(true))),
		gatedTool(t, "b", "B", tool.WithIsEnabled(log.fn(false))),
		gatedTool(t, "c", "C")))
	fake := faketest.New(calls(call("1", "a", `{}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := toolLists(fake.Requests()); got != "[a c] [a c]" {
		t.Fatalf("tools = %s", got)
	}
	if got := fmt.Sprint(log.calls); got != "[A/a@0 A/b@0 A/a@0 A/b@0]" {
		t.Fatalf("calls = %s", got)
	}
}

func TestIsEnabledRequestOrderAcrossKinds(t *testing.T) {
	var log enableLog
	child := mustAgent(t, "C", agent.WithModel("c"))
	dest := mustAgent(t, "D", agent.WithModel("d"))
	a := mustAgent(t, "A", agent.WithModel("m"),
		agent.WithTools(gatedTool(t, "f", "F", tool.WithIsEnabled(log.fn(true)))),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"), agent.WithAgentToolIsEnabled(log.fn(false)))),
		agent.WithHandoffs(agent.HandoffTo(dest, agent.WithHandoffIsEnabled(log.fn(false)))))
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(log.calls); got != "[A/f@0 A/ask@0 A/transfer_to_d@0]" {
		t.Fatalf("calls = %s", got)
	}
	if got := toolLists(fake.Requests()); got != "[f]" {
		t.Fatalf("tools = %s", got)
	}
}

type adminKey struct{}

func TestIsEnabledFromContext(t *testing.T) {
	adminOnly := func(ctx context.Context, _ tool.IsEnabledInput) (bool, error) {
		admin, _ := ctx.Value(adminKey{}).(bool)
		return admin, nil
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(gatedTool(t, "drop_table", "ok", tool.WithIsEnabled(adminOnly)), gatedTool(t, "read", "ok")))
	for _, admin := range []bool{true, false} {
		fake := faketest.New(text("ok"))
		ctx := context.WithValue(context.Background(), adminKey{}, admin)
		if _, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi")); err != nil {
			t.Fatal(err)
		}
		want := map[bool]string{true: "[drop_table read]", false: "[read]"}[admin]
		if got := toolLists(fake.Requests()); got != want {
			t.Fatalf("admin=%v tools=%s", admin, got)
		}
	}
}

func TestIsEnabledSharedFunctionByName(t *testing.T) {
	onlySearch := func(_ context.Context, in tool.IsEnabledInput) (bool, error) { return in.Name == "search", nil }
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(
		gatedTool(t, "search", "S", tool.WithIsEnabled(onlySearch)),
		gatedTool(t, "write", "W", tool.WithIsEnabled(onlySearch))))
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := toolLists(fake.Requests()); got != "[search]" {
		t.Fatalf("tools = %s", got)
	}
}

func TestIsEnabledNestedInput(t *testing.T) {
	var in tool.IsEnabledInput
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(gatedTool(t, "x", "X", tool.WithIsEnabled(func(_ context.Context, i tool.IsEnabledInput) (bool, error) {
		in = i
		return true, nil
	}))))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
	fake := faketest.New(calls(call("c1", "ask", `{"input":"q"}`)), text("child answer"), text("parent done"))
	if _, err := runWith(t, fake, parent, "hi"); err != nil {
		t.Fatal(err)
	}
	if in.Agent != child.Info() || in.Depth != 1 || in.ParentCallID != "c1" || in.Name != "x" {
		t.Fatalf("input = %+v", in)
	}
}

func TestIsEnabledDisabledHandoffNotOffered(t *testing.T) {
	dest := mustAgent(t, "Billing", agent.WithModel("b"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(gatedTool(t, "x", "X")), agent.WithHandoffs(agent.HandoffTo(dest, agent.WithHandoffIsEnabled(enabledIf(false)))))
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := toolLists(fake.Requests()); got != "[x]" {
		t.Fatalf("tools = %s", got)
	}
}

func TestIsEnabledToolChoice(t *testing.T) {
	t.Run("named choice of a disabled tool", func(t *testing.T) {
		a := mustAgent(t, "A", agent.WithModel("m"),
			agent.WithTools(gatedTool(t, "a", "A"), gatedTool(t, "b", "B", tool.WithIsEnabled(enabledIf(false)))),
			agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool("b")}))
		fake := faketest.New(text("ok"))
		if _, err := runWith(t, fake, a, "hi"); err != nil {
			t.Fatal(err)
		}
		req := fake.Requests()[0]
		if req.Settings.ToolChoice != (model.ToolChoice{}) || fmt.Sprint(toolNames(req.Tools)) != "[a]" {
			t.Fatalf("choice=%+v tools=%v", req.Settings.ToolChoice, toolNames(req.Tools))
		}
	})
	t.Run("named choice of an enabled tool", func(t *testing.T) {
		a := mustAgent(t, "A", agent.WithModel("m"),
			agent.WithTools(gatedTool(t, "a", "A", tool.WithIsEnabled(enabledIf(true))), gatedTool(t, "b", "B", tool.WithIsEnabled(enabledIf(false)))),
			agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool("a")}))
		fake := faketest.New(text("ok"))
		if _, err := runWith(t, fake, a, "hi"); err != nil {
			t.Fatal(err)
		}
		if got := fake.Requests()[0].Settings.ToolChoice; got != model.ToolChoiceTool("a") {
			t.Fatalf("choice = %+v", got)
		}
	})
	t.Run("everything disabled", func(t *testing.T) {
		a := mustAgent(t, "A", agent.WithModel("m"),
			agent.WithTools(gatedTool(t, "a", "A", tool.WithIsEnabled(enabledIf(false)))),
			agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceRequired}))
		fake := faketest.New(text("ok"))
		if _, err := runWith(t, fake, a, "hi"); err != nil {
			t.Fatal(err)
		}
		req := fake.Requests()[0]
		if req.Tools != nil || req.Settings.ToolChoice != (model.ToolChoice{}) {
			t.Fatalf("tools=%v choice=%+v", req.Tools, req.Settings.ToolChoice)
		}
	})
}

func TestIsEnabledNoFunctionsNoSet(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(gatedTool(t, "a", "A")))
	s := newRunState(a, "hi")
	if err := s.resolveEnabled(context.Background()); err != nil || s.disabled != nil || agentimpl.HasEnablement(a) {
		t.Fatalf("err=%v disabled=%v has=%v", err, s.disabled, agentimpl.HasEnablement(a))
	}
	b := mustAgent(t, "B", agent.WithModel("m"), agent.WithTools(gatedTool(t, "a", "A", tool.WithIsEnabled(enabledIf(true)))))
	s = newRunState(b, "hi")
	if err := s.resolveEnabled(context.Background()); err != nil || s.disabled != nil || !agentimpl.HasEnablement(b) {
		t.Fatalf("all enabled: err=%v disabled=%v", err, s.disabled)
	}
}

// --- 2.2 calls to disabled operations ---

func TestIsEnabledCallToDisabledTool(t *testing.T) {
	cases := map[string][]items.FunctionCall{
		"alone":        {call("1", "b", `{}`)},
		"with enabled": {call("1", "a", `{}`), call("2", "b", `{}`)},
	}
	for name, cs := range cases {
		t.Run(name, func(t *testing.T) {
			ran := 0
			a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(
				ranTool(t, "a", "A", &ran),
				gatedTool(t, "b", "B", tool.WithIsEnabled(enabledIf(false)))))
			fake := faketest.New(calls(cs...), text("done"))
			_, err := runWith(t, fake, a, "hi")
			if !errors.Is(err, ErrToolNotFound) || ran != 0 {
				t.Fatalf("err=%v ran=%d", err, ran)
			}
		})
	}
}

func TestIsEnabledCallToDisabledHandoff(t *testing.T) {
	dest := mustAgent(t, "Billing", agent.WithModel("b"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(dest, agent.WithHandoffIsEnabled(enabledIf(false)))))
	fake := faketest.New(calls(call("h", "transfer_to_billing", `{}`)), text("from billing"))
	_, err := runWith(t, fake, a, "hi")
	if !errors.Is(err, ErrToolNotFound) || errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("err = %v", err)
	}
	if len(requestsFor(fake, "b")) != 0 {
		t.Fatal("handed off to a disabled handoff")
	}
}

func TestIsEnabledChangesBetweenTurns(t *testing.T) {
	n := 0
	secondTurnOnly := func(context.Context, tool.IsEnabledInput) (bool, error) {
		n++
		return n > 1, nil
	}
	ran := 0
	fnTool, err := tool.FunctionOf("late", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { ran++; return "L", nil }, tool.WithIsEnabled(secondTurnOnly))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool, gatedTool(t, "x", "X")))
	fake := faketest.New(calls(call("1", "x", `{}`)), calls(call("2", "late", `{}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := toolLists(fake.Requests()); got != "[x] [late x] [late x]" || ran != 1 {
		t.Fatalf("tools=%s ran=%d", got, ran)
	}
}

// --- 2.3 order with hooks ---

func TestIsEnabledHookOrder(t *testing.T) {
	var log []string
	a := mustAgent(t, "A", agent.WithModel("m"),
		agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) {
			log = append(log, "instructions")
			return "i", nil
		}),
		agent.WithTools(gatedTool(t, "a", "A", tool.WithIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) {
			log = append(log, "is_enabled")
			return false, nil
		})), gatedTool(t, "b", "B")))
	hooks := hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error {
			log = append(log, "agent_start")
			return nil
		},
		OnLLMStart: func(_ context.Context, i hooks.LLMStartInfo) error {
			log = append(log, "llm_start:"+fmt.Sprint(toolNames(i.Request.Tools)))
			return nil
		},
	}
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi", WithRunHooks(hooks)); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(log); got != "[agent_start instructions is_enabled llm_start:[b]]" {
		t.Fatalf("order = %s", got)
	}
}

// --- 3.1 failures ---

func TestIsEnabledFailures(t *testing.T) {
	cases := map[string]struct {
		fn    tool.IsEnabledFunc
		cause error
	}{
		"error": {func(context.Context, tool.IsEnabledInput) (bool, error) { return true, errEnableTest }, errEnableTest},
		"panic": {func(context.Context, tool.IsEnabledInput) (bool, error) { panic("panic value") }, nil},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			later := 0
			a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(
				gatedTool(t, "first", "F", tool.WithIsEnabled(c.fn)),
				gatedTool(t, "second", "S", tool.WithIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) {
					later++
					return true, nil
				}))))
			fake := faketest.New(text("ok"))
			res, err := runWith(t, fake, a, "hi", WithMaxTurns(1))
			var ie *IsEnabledError
			if res != nil || !errors.As(err, &ie) || ie.AgentID != a.ID() || ie.Name != "first" {
				t.Fatalf("res=%v err=%v", res, err)
			}
			if errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrTotalTurnsExceeded) {
				t.Fatalf("a turn was charged: %v", err)
			}
			if c.cause != nil && !errors.Is(err, c.cause) {
				t.Fatalf("cause lost: %v", err)
			}
			if c.cause == nil && (ie.Err != nil || strings.Contains(err.Error(), "panic value")) {
				t.Fatalf("panic leaked: %v", err)
			}
			if later != 0 || fake.Calls() != 0 {
				t.Fatalf("later=%d provider calls=%d", later, fake.Calls())
			}
		})
	}
}

func TestIsEnabledCancellationWins(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(gatedTool(t, "x", "X", tool.WithIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) {
		cancel()
		return false, errEnableTest
	}))))
	fake := faketest.New(text("ok"))
	_, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, ErrIsEnabledFailed) || fake.Calls() != 0 {
		t.Fatalf("err=%v calls=%d", err, fake.Calls())
	}
}

func TestIsEnabledNestedFailure(t *testing.T) {
	failing := func(context.Context, tool.IsEnabledInput) (bool, error) { return false, errEnableTest }
	build := func(t *testing.T) (*agent.Agent, *faketest.Provider) {
		child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(gatedTool(t, "x", "X", tool.WithIsEnabled(failing))))
		parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
		return parent, faketest.New(calls(call("c1", "ask", `{"input":"q"}`)), text("parent done"))
	}
	t.Run("as-result", func(t *testing.T) {
		parent, fake := build(t)
		res, err := runWith(t, fake, parent, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
		if err != nil || res.FinalOutput != "parent done" {
			t.Fatalf("res=%v err=%v", res, err)
		}
		got := toolResults(fake.Requests()[1])
		if len(got) != 1 || !strings.HasPrefix(got[0], "c1=") || !strings.HasSuffix(got[0], "!error") || strings.Contains(got[0], "flag service") {
			t.Fatalf("tool results = %v", got)
		}
		if len(requestsFor(fake, "c")) != 0 {
			t.Fatal("child provider called")
		}
	})
	t.Run("abort", func(t *testing.T) {
		parent, fake := build(t)
		_, err := runWith(t, fake, parent, "hi")
		if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, ErrIsEnabledFailed) {
			t.Fatalf("err = %v", err)
		}
	})
}

// --- 4.1 streams ---

func TestIsEnabledStreamedMatchesPlain(t *testing.T) {
	build := func(n *int) *agent.Agent {
		return mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(
			gatedTool(t, "a", "A", tool.WithIsEnabled(func(context.Context, tool.IsEnabledInput) (bool, error) {
				*n++
				return *n%2 == 1, nil
			})),
			gatedTool(t, "b", "B")))
	}
	responses := func() *faketest.Provider {
		return faketest.New(calls(call("1", "b", `{}`)), text("done"))
	}
	var plainN, streamN int
	plain := responses()
	if _, err := runWith(t, plain, build(&plainN), "hi"); err != nil {
		t.Fatal(err)
	}
	streamed := responses()
	s := mustStream(t, mustRunner(t, WithProvider(streamed)), build(&streamN), "hi")
	collect(s)
	if _, err := s.Result(); err != nil {
		t.Fatal(err)
	}
	if plainN != streamN || toolLists(plain.Requests()) != toolLists(streamed.Requests()) || toolLists(plain.Requests()) != "[a b] [b]" {
		t.Fatalf("plain %d %s, streamed %d %s", plainN, toolLists(plain.Requests()), streamN, toolLists(streamed.Requests()))
	}
}
