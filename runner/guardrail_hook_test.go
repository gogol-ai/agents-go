package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// guardLog records hook events in order, guardrail events in detail.
type guardLog struct {
	events []string
	infos  []hooks.GuardrailInfo
}

func (l *guardLog) hooks() hooks.Hooks {
	return hooks.Hooks{
		OnAgentStart: func(_ context.Context, i hooks.AgentStartInfo) error {
			l.events = append(l.events, "start:"+i.Agent.Name)
			return nil
		},
		OnAgentEnd: func(_ context.Context, i hooks.AgentEndInfo) error {
			l.events = append(l.events, "end:"+i.Agent.Name)
			return nil
		},
		OnLLMEnd: func(context.Context, hooks.LLMEndInfo) error { l.events = append(l.events, "llm_end"); return nil },
		OnToolStart: func(_ context.Context, i hooks.ToolStartInfo) error {
			l.events = append(l.events, "tool:"+i.Call.ID)
			return nil
		},
		OnGuardrail: func(_ context.Context, i hooks.GuardrailInfo) error {
			l.events = append(l.events, fmt.Sprintf("guard:%s:%s", i.Guardrail, i.Verdict))
			l.infos = append(l.infos, i)
			return nil
		},
	}
}

func hookInGuard(t *testing.T, name string, trip bool, opts ...guardrail.InputOption) *guardrail.Input {
	t.Helper()
	g, err := guardrail.NewInput(name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: trip}, nil
	}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func hookOutGuard(t *testing.T, name string) *guardrail.Output {
	t.Helper()
	g, err := guardrail.OutputOf(name, func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestGuardrailHookBlockingInput(t *testing.T) {
	var log guardLog
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "A", false), hookInGuard(t, "B", false)))
	r := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunHooks(log.hooks()))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log.events, ","); got != "guard:A:passed,guard:B:passed,start:a,llm_end,end:a" {
		t.Fatalf("events = %s", got)
	}
	i := log.infos[0]
	if i.Kind != guardrail.KindInput || i.Agent != a.Info() || i.RunLevel || i.Parallel || i.Started.IsZero() || i.Err != nil {
		t.Fatalf("info = %+v", i)
	}
}

func TestGuardrailHookTripwireStops(t *testing.T) {
	var log guardLog
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "A", true), hookInGuard(t, "B", false)))
	fake := faketest.New(text("never"))
	_, err := mustRunner(t, WithProvider(fake), WithRunHooks(log.hooks())).Run(context.Background(), a, items.UserMessage("hi"))
	var te *guardrail.TripwireError
	if !errors.As(err, &te) || fake.Calls() != 0 {
		t.Fatalf("err = %v", err)
	}
	if got := strings.Join(log.events, ","); got != "guard:A:tripped" {
		t.Fatalf("events = %s", got)
	}
}

func TestGuardrailHookParallel(t *testing.T) {
	var log guardLog
	var stacks string
	hk := log.hooks()
	inner := hk.OnGuardrail
	hk.OnGuardrail = func(ctx context.Context, i hooks.GuardrailInfo) error {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, false)])
		return inner(ctx, i)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "P", false, guardrail.WithParallel())))
	if _, err := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunHooks(hk)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log.events, ","); got != "start:a,guard:P:passed,llm_end,end:a" {
		t.Fatalf("events = %s", got)
	}
	if !log.infos[0].Parallel || !strings.Contains(stacks, "TestGuardrailHookParallel") {
		t.Fatalf("not reported on the Run goroutine: %+v", log.infos[0])
	}

	// A parallel tripwire is still reported.
	log = guardLog{}
	hk = log.hooks()
	a = mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "T", true, guardrail.WithParallel())))
	_, err := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunHooks(hk)).Run(context.Background(), a, items.UserMessage("hi"))
	var te *guardrail.TripwireError
	if !errors.As(err, &te) || strings.Join(log.events, ",") != "start:a,guard:T:tripped" {
		t.Fatalf("err = %v, events = %v", err, log.events)
	}
}

func TestGuardrailHookRunLevelOutput(t *testing.T) {
	var log guardLog
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputGuardrails(hookOutGuard(t, "own")))
	r := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunHooks(log.hooks()),
		WithRunOutputGuardrails(hookOutGuard(t, "runner")), WithRunInputGuardrails(hookInGuard(t, "rin", false)))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log.events, ","); got != "guard:rin:passed,start:a,llm_end,guard:own:passed,guard:runner:passed,end:a" {
		t.Fatalf("events = %s", got)
	}
	if !log.infos[0].RunLevel || log.infos[1].RunLevel || !log.infos[2].RunLevel || log.infos[2].Kind != guardrail.KindOutput {
		t.Fatalf("infos = %+v", log.infos)
	}
}

func TestGuardrailHookTiming(t *testing.T) {
	var log guardLog
	slow, _ := guardrail.NewInput("slow", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		time.Sleep(50 * time.Millisecond)
		return guardrail.Result{}, nil
	})
	before := time.Now()
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(slow))
	if _, err := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunHooks(log.hooks())).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	i := log.infos[0]
	if i.Started.Before(before) || i.Duration < 50*time.Millisecond {
		t.Fatalf("started %v (before %v), duration %v", i.Started, before, i.Duration)
	}
}

func TestGuardrailHookFailures(t *testing.T) {
	boom := errors.New("boom")
	failing := hooks.Hooks{OnGuardrail: func(context.Context, hooks.GuardrailInfo) error { return boom }}

	// After a passing guardrail the hook error fails the Run before the model.
	fake := faketest.New(text("never"))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "A", false)))
	_, err := mustRunner(t, WithProvider(fake), WithRunHooks(failing)).Run(context.Background(), a, items.UserMessage("hi"))
	var he *hooks.Error
	if !errors.As(err, &he) || he.Hook != hooks.Guardrail || !errors.Is(err, boom) || fake.Calls() != 0 {
		t.Fatalf("pass: err = %v", err)
	}

	// After a tripwire the tripwire error wins.
	a = mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "T", true)))
	_, err = mustRunner(t, WithProvider(fake), WithRunHooks(failing)).Run(context.Background(), a, items.UserMessage("hi"))
	var te *guardrail.TripwireError
	if !errors.As(err, &te) || errors.Is(err, boom) {
		t.Fatalf("tripwire: err = %v", err)
	}

	// A failing guardrail is reported with its error.
	var got hooks.GuardrailInfo
	bad, _ := guardrail.NewInput("bad", func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, boom })
	a = mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(bad))
	_, err = mustRunner(t, WithProvider(fake), WithRunHooks(hooks.Hooks{OnGuardrail: func(_ context.Context, i hooks.GuardrailInfo) error { got = i; return nil }})).Run(context.Background(), a, items.UserMessage("hi"))
	var ge *guardrail.Error
	if !errors.As(err, &ge) || got.Verdict != hooks.GuardrailFailed || !errors.Is(got.Err, boom) {
		t.Fatalf("failure: err = %v, info = %+v", err, got)
	}

	// Cancellation during the hook takes precedence.
	ctx, cancel := context.WithCancel(context.Background())
	a = mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "A", false)))
	_, err = mustRunner(t, WithProvider(fake), WithRunHooks(hooks.Hooks{OnGuardrail: func(context.Context, hooks.GuardrailInfo) error { cancel(); return boom }})).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel: err = %v", err)
	}
}

func TestGuardrailHookNoGoroutines(t *testing.T) {
	var stacks string
	hk := hooks.Hooks{OnGuardrail: func(context.Context, hooks.GuardrailInfo) error {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		return nil
	}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(hookInGuard(t, "A", false)), agent.WithOutputGuardrails(hookOutGuard(t, "O")))
	if _, err := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunHooks(hk)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
}

func toolWithGuards(t *testing.T, name string, opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`), noopHandler, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func TestGuardrailHookToolGuardrails(t *testing.T) {
	reject, _ := tool.NewInputGuardrail("deny", func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.RejectContent("no"), nil
	})
	allowIn, _ := tool.NewInputGuardrail("allow", func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	checkOut, _ := tool.NewOutputGuardrail("check", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	denied := toolWithGuards(t, "denied", tool.WithInputGuardrails(reject))
	ok := toolWithGuards(t, "ok", tool.WithInputGuardrails(allowIn), tool.WithOutputGuardrails(checkOut))
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(denied, ok))
	fake := faketest.New(calls(hcall("c1", "denied"), hcall("c2", "ok")), text("done"))
	var log guardLog
	if _, err := mustRunner(t, WithProvider(fake), WithRunHooks(log.hooks())).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log.events, ","); got != "start:a,llm_end,guard:deny:rejected,guard:allow:passed,tool:c2,guard:check:passed,llm_end,end:a" {
		t.Fatalf("events = %s", got)
	}
	d := log.infos[0]
	if d.Kind != guardrail.KindToolInput || d.CallID != "c1" || d.ToolName != "denied" || log.infos[2].Kind != guardrail.KindToolOutput || log.infos[2].CallID != "c2" {
		t.Fatalf("infos = %+v", log.infos)
	}

	// A tool tripwire is reported, then fails the Run.
	trip, _ := tool.NewInputGuardrail("trip", func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Tripwire("x"), nil
	})
	a = mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(toolWithGuards(t, "t", tool.WithInputGuardrails(trip))))
	log = guardLog{}
	_, err := mustRunner(t, WithProvider(faketest.New(calls(hcall("c1", "t")))), WithRunHooks(log.hooks())).Run(context.Background(), a, items.UserMessage("hi"))
	var te *guardrail.TripwireError
	if !errors.As(err, &te) || log.infos[0].Verdict != hooks.GuardrailTripped {
		t.Fatalf("tripwire: err = %v, infos = %+v", err, log.infos)
	}

	// A failing tool guardrail is reported as failed.
	boom := errors.New("boom")
	bad, _ := tool.NewOutputGuardrail("bad", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.GuardrailDecision{}, boom
	})
	a = mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(toolWithGuards(t, "t", tool.WithOutputGuardrails(bad))))
	log = guardLog{}
	_, err = mustRunner(t, WithProvider(faketest.New(calls(hcall("c1", "t")))), WithRunHooks(log.hooks())).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, boom) || log.infos[0].Verdict != hooks.GuardrailFailed || !errors.Is(log.infos[0].Err, boom) {
		t.Fatalf("failure: err = %v, infos = %+v", err, log.infos)
	}
}

func TestGuardrailHookConcurrentToolOutput(t *testing.T) {
	var ids []string
	var stacks []string
	out, _ := tool.NewOutputGuardrail("o", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	hk := hooks.Hooks{OnGuardrail: func(_ context.Context, i hooks.GuardrailInfo) error {
		buf := make([]byte, 1<<16)
		stacks = append(stacks, string(buf[:runtime.Stack(buf, false)]))
		ids = append(ids, i.CallID)
		return nil
	}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(toolWithGuards(t, "x", tool.WithOutputGuardrails(out)), toolWithGuards(t, "y", tool.WithOutputGuardrails(out))))
	fake := faketest.New(calls(hcall("c1", "x"), hcall("c2", "y")), text("done"))
	if _, err := mustRunner(t, WithProvider(fake), WithToolConcurrency(2), WithRunHooks(hk)).Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if strings.Join(ids, ",") != "c1,c2" {
		t.Fatalf("ids = %v", ids)
	}
	for _, s := range stacks {
		if !strings.Contains(s, "TestGuardrailHookConcurrentToolOutput") {
			t.Fatal("tool output guardrail reported off the Run goroutine")
		}
	}
}
