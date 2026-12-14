package runner

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// countingInstructions returns an instructions function that answers
// "<prefix> <n>" on its n-th call and counts its calls.
func countingInstructions(prefix string, n *int) agent.InstructionsFunc {
	return func(context.Context, agent.InstructionsInput) (string, error) {
		*n++
		return fmt.Sprintf("%s %d", prefix, *n), nil
	}
}

func constInstructions(s string) agent.InstructionsFunc {
	return func(context.Context, agent.InstructionsInput) (string, error) { return s, nil }
}

func instructionsOf(reqs []model.Request) []string {
	out := make([]string, len(reqs))
	for i, r := range reqs {
		out[i] = r.Instructions
	}
	return out
}

// --- 1.1 configuration ---

func TestInstructionsFuncConfiguration(t *testing.T) {
	fn := constInstructions("x")
	cases := []struct {
		name    string
		opts    []agent.Option
		ok      bool
		static  string
		hasFunc bool
	}{
		{"none", nil, true, "", false},
		{"static", []agent.Option{agent.WithInstructions("a")}, true, "a", false},
		{"static twice", []agent.Option{agent.WithInstructions("a"), agent.WithInstructions("b")}, true, "b", false},
		{"function", []agent.Option{agent.WithInstructionsFunc(fn)}, true, "", true},
		{"nil function", []agent.Option{agent.WithInstructionsFunc(nil)}, false, "", false},
		{"function twice", []agent.Option{agent.WithInstructionsFunc(fn), agent.WithInstructionsFunc(fn)}, false, "", false},
		{"static then function", []agent.Option{agent.WithInstructions("a"), agent.WithInstructionsFunc(fn)}, false, "", false},
		{"function then static", []agent.Option{agent.WithInstructionsFunc(fn), agent.WithInstructions("a")}, false, "", false},
		{"empty static then function", []agent.Option{agent.WithInstructions(""), agent.WithInstructionsFunc(fn)}, false, "", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a, err := agent.New("A", append([]agent.Option{agent.WithModel("m")}, c.opts...)...)
			if !c.ok {
				if !errors.Is(err, agent.ErrInvalid) || a != nil {
					t.Fatalf("agent=%v err=%v, want agent.ErrInvalid", a, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if a.Instructions() != c.static || a.HasInstructionsFunc() != c.hasFunc {
				t.Fatalf("Instructions()=%q HasInstructionsFunc()=%v", a.Instructions(), a.HasInstructionsFunc())
			}
		})
	}
}

// --- 1.2 error contract ---

var errInstructionsTest = errors.New("no locale")

func TestInstructionsErrorContract(t *testing.T) {
	e := &agent.InstructionsError{AgentID: "a1", Err: errInstructionsTest}
	if !errors.Is(e, agent.ErrInstructionsFailed) || !errors.Is(e, errInstructionsTest) {
		t.Fatalf("error does not match its sentinels: %v", e)
	}
	var ie *agent.InstructionsError
	if !errors.As(fmt.Errorf("wrapped: %w", e), &ie) || ie.AgentID != "a1" {
		t.Fatal("errors.As does not extract fields")
	}
	for _, s := range []error{hooks.ErrFailed, tool.ErrExecution, model.ErrInvalidResponse, agent.ErrToolUseBehavior, guardrail.ErrFailed} {
		if errors.Is(e, s) {
			t.Fatalf("instructions error matches %v", s)
		}
	}
	p := &agent.InstructionsError{AgentID: "a1"}
	if !errors.Is(p, agent.ErrInstructionsFailed) || !strings.Contains(p.Error(), "panicked") {
		t.Fatalf("panic error = %v", p)
	}
}

// --- 2.1 resolution per request ---

func TestInstructionsFuncCalledPerRequest(t *testing.T) {
	n := 0
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")), agent.WithInstructionsFunc(countingInstructions("turn", &n)))
	fake := faketest.New(calls(call("1", "x", `{}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(instructionsOf(fake.Requests())); n != 2 || got != "[turn 1 turn 2]" {
		t.Fatalf("calls=%d instructions=%s", n, got)
	}
}

// --- 2.2 input and order ---

type userKey struct{}

func TestInstructionsFuncReadsContext(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructionsFunc(func(ctx context.Context, _ agent.InstructionsInput) (string, error) {
		return "Address the user as " + ctx.Value(userKey{}).(string) + ".", nil
	}))
	fake := faketest.New(text("ok"))
	ctx := context.WithValue(context.Background(), userKey{}, "Ada")
	if _, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := fake.Requests()[0].Instructions; got != "Address the user as Ada." {
		t.Fatalf("instructions = %q", got)
	}
}

func TestInstructionsFuncEmptyResult(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructionsFunc(constInstructions("")))
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := fake.Requests()[0].Instructions; got != "" {
		t.Fatalf("instructions = %q", got)
	}
}

func TestInstructionsFuncAfterHandoff(t *testing.T) {
	var seen []string
	record := func(tag string) agent.InstructionsFunc {
		return func(_ context.Context, in agent.InstructionsInput) (string, error) {
			seen = append(seen, tag+":"+in.Agent.Name)
			return tag, nil
		}
	}
	b := mustAgent(t, "B", agent.WithModel("b"), agent.WithInstructionsFunc(record("for B")))
	a := mustAgent(t, "A", agent.WithModel("a"), agent.WithInstructionsFunc(record("for A")), agent.WithHandoffs(agent.HandoffTo(b)))
	fake := faketest.New(calls(call("h", "transfer_to_b", `{}`)), text("from B"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(seen); got != "[for A:A for B:B]" {
		t.Fatalf("calls = %s", got)
	}
	if got := fmt.Sprint(instructionsOf(fake.Requests())); got != "[for A for B]" {
		t.Fatalf("instructions = %s", got)
	}
}

func TestInstructionsFuncNestedInput(t *testing.T) {
	var in agent.InstructionsInput
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithInstructionsFunc(func(_ context.Context, i agent.InstructionsInput) (string, error) {
		in = i
		return "child", nil
	}))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
	fake := faketest.New(calls(call("c1", "ask", `{"input":"q"}`)), text("child answer"), text("parent done"))
	if _, err := runWith(t, fake, parent, "hi"); err != nil {
		t.Fatal(err)
	}
	if in.Agent != child.Info() || in.Depth != 1 || in.ParentCallID != "c1" {
		t.Fatalf("input = %+v", in)
	}
	if got := requestsFor(fake, "c")[0].Instructions; got != "child" {
		t.Fatalf("child instructions = %q", got)
	}
}

func TestInstructionsFuncHookOrder(t *testing.T) {
	var log []string
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) {
		log = append(log, "instructions")
		return "be brief", nil
	}))
	hooks := hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error {
			log = append(log, "agent_start")
			return nil
		},
		OnLLMStart: func(_ context.Context, i hooks.LLMStartInfo) error {
			log = append(log, "llm_start:"+i.Request.Instructions)
			return nil
		},
	}
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi", WithRunHooks(hooks)); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(log); got != "[agent_start instructions llm_start:be brief]" {
		t.Fatalf("order = %s", got)
	}
}

// --- 2.3 failures ---

func TestInstructionsFuncFailures(t *testing.T) {
	cases := map[string]struct {
		fn    agent.InstructionsFunc
		cause error
	}{
		"error": {func(context.Context, agent.InstructionsInput) (string, error) { return "secret", errInstructionsTest }, errInstructionsTest},
		"panic": {func(context.Context, agent.InstructionsInput) (string, error) { panic("panic value") }, nil},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructionsFunc(c.fn))
			fake := faketest.New(text("ok"))
			res, err := runWith(t, fake, a, "hi", WithMaxTurns(1))
			var ie *agent.InstructionsError
			if res != nil || !errors.As(err, &ie) || ie.AgentID != a.ID() {
				t.Fatalf("res=%v err=%v", res, err)
			}
			if errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrTotalTurnsExceeded) {
				t.Fatalf("a turn was charged: %v", err)
			}
			if c.cause != nil && !errors.Is(err, c.cause) {
				t.Fatalf("cause lost: %v", err)
			}
			if c.cause == nil && ie.Err != nil {
				t.Fatalf("panic kept a cause: %v", ie.Err)
			}
			if msg := err.Error(); strings.Contains(msg, "secret") || strings.Contains(msg, "panic value") {
				t.Fatalf("error leaks text: %s", msg)
			}
			if fake.Calls() != 0 {
				t.Fatalf("provider called %d times", fake.Calls())
			}
		})
	}
}

func TestInstructionsFuncCancellationWins(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructionsFunc(func(context.Context, agent.InstructionsInput) (string, error) {
		cancel()
		return "", errInstructionsTest
	}))
	fake := faketest.New(text("ok"))
	_, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, agent.ErrInstructionsFailed) {
		t.Fatalf("err = %v", err)
	}
	if fake.Calls() != 0 {
		t.Fatalf("provider called %d times", fake.Calls())
	}
}

func TestInstructionsFuncNestedFailure(t *testing.T) {
	failing := func(context.Context, agent.InstructionsInput) (string, error) { return "", errInstructionsTest }
	build := func(t *testing.T) (*agent.Agent, *faketest.Provider) {
		child := mustAgent(t, "C", agent.WithModel("c"), agent.WithInstructionsFunc(failing))
		parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
		return parent, faketest.New(calls(call("c1", "ask", `{"input":"q"}`)), text("parent done"))
	}
	t.Run("as-result", func(t *testing.T) {
		parent, fake := build(t)
		res, err := runWith(t, fake, parent, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
		if err != nil || res.FinalOutput != "parent done" {
			t.Fatalf("res=%v err=%v", res, err)
		}
		if len(requestsFor(fake, "c")) != 0 {
			t.Fatal("child provider called")
		}
		got := toolResults(fake.Requests()[1])
		if len(got) != 1 || !strings.HasPrefix(got[0], "c1=") || !strings.HasSuffix(got[0], "!error") || strings.Contains(got[0], "no locale") {
			t.Fatalf("tool results = %v", got)
		}
	})
	t.Run("abort", func(t *testing.T) {
		parent, fake := build(t)
		_, err := runWith(t, fake, parent, "hi")
		if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, agent.ErrInstructionsFailed) {
			t.Fatalf("err = %v", err)
		}
	})
}

// --- 3.1 streams and Sessions ---

func TestInstructionsFuncStreamedMatchesPlain(t *testing.T) {
	responses := func() *faketest.Provider {
		return faketest.New(calls(call("1", "x", `{}`)), text("done"))
	}
	var plainN, streamN int
	plainA := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")), agent.WithInstructionsFunc(countingInstructions("turn", &plainN)))
	streamA := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")), agent.WithInstructionsFunc(countingInstructions("turn", &streamN)))
	plain := responses()
	if _, err := runWith(t, plain, plainA, "hi"); err != nil {
		t.Fatal(err)
	}
	streamed := responses()
	s := mustStream(t, mustRunner(t, WithProvider(streamed)), streamA, "hi")
	for _, ev := range collect(s) {
		if ie, ok := ev.(ItemEvent); ok && strings.HasPrefix(ie.Item.Text, "turn ") {
			t.Fatalf("stream item carries instructions: %+v", ie.Item)
		}
	}
	if _, err := s.Result(); err != nil {
		t.Fatal(err)
	}
	if plainN != streamN || fmt.Sprint(instructionsOf(plain.Requests())) != fmt.Sprint(instructionsOf(streamed.Requests())) {
		t.Fatalf("plain %d %v, streamed %d %v", plainN, instructionsOf(plain.Requests()), streamN, instructionsOf(streamed.Requests()))
	}
}

func TestInstructionsFuncWithSession(t *testing.T) {
	n := 0
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInstructionsFunc(countingInstructions("run", &n)))
	fake := faketest.New(text("one"), text("two"))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	for _, in := range []string{"hi", "more"} {
		if _, err := r.Run(context.Background(), a, items.UserMessage(in), WithSession(s)); err != nil {
			t.Fatal(err)
		}
	}
	h, err := s.Load(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(h.Items); got != "u:hi a:one u:more a:two" {
		t.Fatalf("session = %s", got)
	}
	if got := fmt.Sprint(instructionsOf(fake.Requests())); got != "[run 1 run 2]" {
		t.Fatalf("instructions = %s", got)
	}
}
