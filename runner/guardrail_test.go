package runner

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// passInput returns a blocking input guardrail that passes with info.
func passInput(t *testing.T, name string, info any, opts ...guardrail.InputOption) *guardrail.Input {
	t.Helper()
	g, err := guardrail.NewInput(name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{Info: info}, nil
	}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// inputGuard wraps fn as an input guardrail.
func inputGuard(t *testing.T, name string, fn guardrail.InputFunc, opts ...guardrail.InputOption) *guardrail.Input {
	t.Helper()
	g, err := guardrail.NewInput(name, fn, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// tripInput returns a blocking input guardrail that trips with info.
func tripInput(t *testing.T, name string, info any, opts ...guardrail.InputOption) *guardrail.Input {
	t.Helper()
	return inputGuard(t, name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: true, Info: info}, nil
	}, opts...)
}

// outputGuard wraps fn as an output guardrail of type T.
func outputGuard[T any](t *testing.T, name string, fn func(context.Context, guardrail.OutputData[T]) (guardrail.Result, error)) *guardrail.Output {
	t.Helper()
	g, err := guardrail.OutputOf[T](name, fn)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func wantTripwire(t *testing.T, err error, kind guardrail.Kind, name string, ag runinfo.AgentID) *guardrail.TripwireError {
	t.Helper()
	var te *guardrail.TripwireError
	if !errors.As(err, &te) || te.Kind != kind || te.Guardrail != name || te.AgentID != ag {
		t.Fatalf("want %s tripwire %q on %s, got %v", kind, name, ag, err)
	}
	return te
}

// --- 1.1 errors ---

func TestGuardrailErrorSentinels(t *testing.T) {
	in := &guardrail.TripwireError{Kind: guardrail.KindInput, Guardrail: "pii", AgentID: "a1", Info: "SECRET-INFO"}
	out := &guardrail.TripwireError{Kind: guardrail.KindOutput, Guardrail: "tone", AgentID: "a2"}
	if !errors.Is(in, guardrail.ErrTripwire) || !errors.Is(in, guardrail.ErrInputTripwire) || errors.Is(in, guardrail.ErrOutputTripwire) {
		t.Fatal("input tripwire sentinels")
	}
	if !errors.Is(out, guardrail.ErrTripwire) || !errors.Is(out, guardrail.ErrOutputTripwire) || errors.Is(out, guardrail.ErrInputTripwire) {
		t.Fatal("output tripwire sentinels")
	}
	cause := errors.New("SECRET-CAUSE-OK")
	ge := &guardrail.Error{Kind: guardrail.KindOutput, Guardrail: "g", AgentID: "a", Err: cause}
	if !errors.Is(ge, guardrail.ErrFailed) || !errors.Is(ge, cause) || errors.Is(ge, guardrail.ErrTripwire) {
		t.Fatal("guardrail failure sentinels")
	}
	others := []error{model.ErrInvalidResponse, tool.ErrExecution, ErrMaxTurnsExceeded, output.ErrInvalidFinal,
		ErrSessionLoad, ErrSessionCommit, session.ErrConflict, ErrAgentToolFailed, context.Canceled}
	for _, e := range []error{in, out, ge} {
		for _, o := range others {
			if errors.Is(e, o) {
				t.Fatalf("%v matches %v", e, o)
			}
		}
	}
	var got *guardrail.TripwireError
	if !errors.As(error(in), &got) || got.Info != "SECRET-INFO" {
		t.Fatal("errors.As")
	}
	if strings.Contains(in.Error(), "SECRET") || !strings.Contains(in.Error(), `"pii"`) || !strings.Contains(in.Error(), "input") {
		t.Fatalf("message: %q", in.Error())
	}
	if (&guardrail.Error{Kind: guardrail.KindInput}).Unwrap()[0] != guardrail.ErrFailed || guardrail.Kind(7).String() != "GuardrailKind(7)" {
		t.Fatal("unwrap or kind string")
	}
}

// --- 1.2 evaluator ---

func TestEvaluateGuardrails(t *testing.T) {
	type ctxKey struct{}
	ctx := context.WithValue(context.Background(), ctxKey{}, "v")
	var calls []string
	mk := func(name string, res guardrail.Result, err error, panics bool) guardrailCheck {
		return guardrailCheck{name: name, run: func(c context.Context) (guardrail.Result, error) {
			calls = append(calls, name)
			if c.Value(ctxKey{}) != "v" {
				t.Errorf("%s: context not passed", name)
			}
			if panics {
				panic("SECRET-PANIC")
			}
			return res, err
		}}
	}
	pass := func(n string, info any) guardrailCheck { return mk(n, guardrail.Result{Info: info}, nil, false) }

	calls = nil
	out, err := evaluateGuardrails(ctx, guardrail.KindInput, "a", []guardrailCheck{pass("g1", 1), pass("g2", 2)}, nil)
	if err != nil || len(out) != 2 || out[0].Guardrail != "g1" || out[1].Result.Info != 2 || out[0].AgentID != "a" {
		t.Fatalf("all pass: %+v %v", out, err)
	}

	calls = nil
	out, err = evaluateGuardrails(ctx, guardrail.KindOutput, "a", []guardrailCheck{
		pass("g1", nil), mk("g2", guardrail.Result{TripwireTriggered: true, Info: "why"}, nil, false), pass("g3", nil),
	}, nil)
	te := wantTripwire(t, err, guardrail.KindOutput, "g2", "a")
	if te.Info != "why" || len(out) != 1 || strings.Join(calls, ",") != "g1,g2" {
		t.Fatalf("trip: %+v calls %v", out, calls)
	}

	boom := errors.New("boom")
	_, err = evaluateGuardrails(ctx, guardrail.KindInput, "a", []guardrailCheck{mk("e", guardrail.Result{}, boom, false)}, nil)
	var ge *guardrail.Error
	if !errors.As(err, &ge) || ge.Guardrail != "e" || !errors.Is(err, boom) {
		t.Fatalf("error: %v", err)
	}

	_, err = evaluateGuardrails(ctx, guardrail.KindInput, "a", []guardrailCheck{mk("p", guardrail.Result{}, nil, true)}, nil)
	if !errors.As(err, &ge) || ge.Guardrail != "p" || strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("panic: %v", err)
	}

	// A tripwire result that also returns an error is a failure.
	_, err = evaluateGuardrails(ctx, guardrail.KindInput, "a", []guardrailCheck{mk("both", guardrail.Result{TripwireTriggered: true}, boom, false)}, nil)
	if !errors.Is(err, guardrail.ErrFailed) || errors.Is(err, guardrail.ErrTripwire) {
		t.Fatalf("both: %v", err)
	}
}

// --- 2.1 registration ---

func TestGuardrailRegistration(t *testing.T) {
	g1, g2 := passInput(t, "g1", nil), passInput(t, "g2", nil)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g1), agent.WithInputGuardrails(g2))
	gs := a.InputGuardrails()
	if len(gs) != 2 || gs[0].Name() != "g1" || gs[1].Name() != "g2" {
		t.Fatal("order across options")
	}
	gs[0] = nil
	if a.InputGuardrails()[0] == nil || a.InputGuardrails()[0].Name() != "g1" {
		t.Fatal("accessor returned shared slice")
	}

	str := outputGuard(t, "s", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	typed := outputGuard(t, "f", func(context.Context, guardrail.OutputData[forecast]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	anyG := outputGuard(t, "any", func(context.Context, guardrail.OutputData[any]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	ot := mustWeatherOut(t)

	ok := [][]agent.Option{
		{agent.WithOutputGuardrails(str)},
		{agent.WithOutputGuardrails(anyG)},
		{agent.WithOutputType(ot), agent.WithOutputGuardrails(typed, anyG)},
		{agent.WithOutputGuardrails(typed), agent.WithOutputType(ot)}, // option order does not matter
	}
	for i, opts := range ok {
		a, err := agent.New("A", append([]agent.Option{agent.WithModel("m")}, opts...)...)
		if err != nil {
			t.Fatalf("ok %d: %v", i, err)
		}
		if len(a.OutputGuardrails()) == 0 {
			t.Fatalf("ok %d: no output guardrails", i)
		}
	}
	bad := [][]agent.Option{
		{agent.WithInputGuardrails(nil)},
		{agent.WithInputGuardrails(&guardrail.Input{})},
		{agent.WithOutputGuardrails(nil)},
		{agent.WithOutputGuardrails(&guardrail.Output{})},
		{agent.WithInputGuardrails(g1, passInput(t, "g1", nil))},
		{agent.WithOutputGuardrails(str), agent.WithOutputGuardrails(str)},
		{agent.WithOutputType(ot), agent.WithOutputGuardrails(str)},
		{agent.WithOutputGuardrails(typed)},
	}
	for i, opts := range bad {
		if _, err := agent.New("A", append([]agent.Option{agent.WithModel("m")}, opts...)...); !errors.Is(err, agent.ErrInvalid) {
			t.Fatalf("bad %d: %v", i, err)
		}
	}
	// Same name in different kinds is allowed.
	in := passInput(t, "same", nil)
	out := outputGuard(t, "same", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(in), agent.WithOutputGuardrails(out))
}
