package runner

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/internal/leakcheck"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
)

func noopCall(id string) faketest.Response {
	return resp(faketest.CallsResponse(items.FunctionCall{ID: id, Name: "noop", Arguments: json.RawMessage(`{}`)}))
}

// assertNoLeftoverGoroutines waits briefly for joined goroutines to finish
// exiting and fails if an SDK goroutine is still alive.
func assertNoLeftoverGoroutines(t *testing.T) {
	t.Helper()
	for range 1000 {
		if len(leakcheck.Goroutines()) == 0 {
			return
		}
		runtime.Gosched()
	}
	t.Fatalf("SDK goroutines still running:\n%s", strings.Join(leakcheck.Goroutines(), "\n\n"))
}

// --- 3.1 blocking input guardrails ---

func TestBlockingInputTripwire(t *testing.T) {
	fake := faketest.New(resp(faketest.TextResponse("never")))
	g := tripInput(t, "pii", map[string]string{"field": "ssn"})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g))
	r := mustRunner(t, WithProvider(fake))
	state := r.newRootState(a, "my SECRET ssn")
	res, err := r.run(context.Background(), state)
	te := wantTripwire(t, err, guardrail.KindInput, "pii", a.ID())
	if res != nil || fake.Calls() != 0 || state.budget.turns != 0 {
		t.Fatalf("res %v, calls %d, turns %d", res, fake.Calls(), state.budget.turns)
	}
	if te.Info.(map[string]string)["field"] != "ssn" || strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("info or leak: %v", err)
	}
}

func TestBlockingInputGuardrailsPassOnce(t *testing.T) {
	var seen []string
	g := inputGuard(t, "g", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		seen = append(seen, in.Agent.Name+":"+in.Input)
		return guardrail.Result{Info: "ok"}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")), agent.WithInputGuardrails(g, passInput(t, "g2", 2)))
	fake := faketest.New(noopCall("1"), noopCall("2"), resp(faketest.TextResponse("done")))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hello"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(seen, ",") != "A:hello" {
		t.Fatalf("evaluations: %v", seen)
	}
	want := &guardrail.Report{Input: []guardrail.Outcome{
		{Guardrail: "g", AgentID: a.ID(), Result: guardrail.Result{Info: "ok"}},
		{Guardrail: "g2", AgentID: a.ID(), Result: guardrail.Result{Info: 2}},
	}}
	if !reflect.DeepEqual(res.Guardrails, want) || res.Turns != 3 {
		t.Fatalf("report %+v turns %d", res.Guardrails, res.Turns)
	}
}

func TestInputGuardrailSeesOnlyNewSessionInput(t *testing.T) {
	var got string
	g := inputGuard(t, "g", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		got = in.Input
		return guardrail.Result{}, nil
	})
	sess := session.NewMemory()
	fake := faketest.New(resp(faketest.TextResponse("first")), resp(faketest.TextResponse("second")))
	r := mustRunner(t, WithProvider(fake))
	plain := mustAgent(t, "A", agent.WithModel("m"))
	if _, err := runSession(t, r, sess, plain, "one"); err != nil {
		t.Fatal(err)
	}
	if _, err := runSession(t, r, sess, mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g)), "two"); err != nil {
		t.Fatal(err)
	}
	if got != "two" {
		t.Fatalf("guardrail input = %q", got)
	}
}

func TestInputGuardrailFailures(t *testing.T) {
	boom := errors.New("boom")
	cases := map[string]guardrail.InputFunc{
		"error": func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, boom },
		"panic": func(context.Context, guardrail.InputData) (guardrail.Result, error) { panic("SECRET") },
	}
	for name, fn := range cases {
		fake := faketest.New(resp(faketest.TextResponse("x")))
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(inputGuard(t, "g", fn)))
		_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
		var ge *guardrail.Error
		if !errors.As(err, &ge) || ge.Kind != guardrail.KindInput || ge.Guardrail != "g" || errors.Is(err, guardrail.ErrTripwire) {
			t.Fatalf("%s: %v", name, err)
		}
		if name == "error" && !errors.Is(err, boom) || strings.Contains(err.Error(), "SECRET") || fake.Calls() != 0 {
			t.Fatalf("%s: cause or leak or calls: %v", name, err)
		}
	}
}

func TestCancellationDuringBlockingGuardrail(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	g := inputGuard(t, "slow", func(ctx context.Context, _ guardrail.InputData) (guardrail.Result, error) {
		cancel()
		<-ctx.Done()
		return guardrail.Result{TripwireTriggered: true}, nil
	})
	fake := faketest.New(resp(faketest.TextResponse("x")))
	_, err := mustRunner(t, WithProvider(fake)).Run(ctx, mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g)), items.UserMessage("q"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, guardrail.ErrTripwire) || fake.Calls() != 0 {
		t.Fatalf("err = %v, calls %d", err, fake.Calls())
	}
}

func TestNoGuardrailsResultUnchanged(t *testing.T) {
	fake := faketest.New(resp(faketest.TextResponse("hi")))
	a := mustAgent(t, "A", agent.WithModel("m"))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil || res.Guardrails != nil {
		t.Fatalf("%v %v", res, err)
	}
	requireTextResult(t, res, "hi", a, 1)
}

func TestBlockingOnlyStartsNoGoroutine(t *testing.T) {
	var stacks []string
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		stacks = leakcheck.Goroutines()
		return faketest.TextResponse("ok"), nil
	})
	out := outputGuard(t, "o", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		if s := leakcheck.Goroutines(); len(s) > 0 {
			stacks = append(stacks, s...)
		}
		return guardrail.Result{}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(passInput(t, "g", nil)), agent.WithOutputGuardrails(out))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	if len(stacks) != 0 {
		t.Fatalf("SDK goroutines: %v", stacks)
	}
}

// --- 3.2 output guardrails ---

func TestOutputTripwireText(t *testing.T) {
	var lastItems []items.Item
	out := outputGuard(t, "tone", func(_ context.Context, in guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: in.Output == "rude" && in.Text == "rude", Info: "rude"}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(out))
	r := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("rude")))))
	state := r.newRootState(a, "q")
	res, err := r.run(context.Background(), state)
	lastItems = state.items
	_ = wantTripwire(t, err, guardrail.KindOutput, "tone", a.ID())
	if res != nil || kinds(lastItems) != "u:q" {
		t.Fatalf("res %v items %s", res, kinds(lastItems))
	}
}

func TestOutputGuardrailStructured(t *testing.T) {
	ot, err := output.TypeOf[*forecast](json.RawMessage(weatherOutSchema))
	if err != nil {
		t.Fatal(err)
	}
	var seen *forecast
	g := outputGuard(t, "mutator", func(_ context.Context, in guardrail.OutputData[*forecast]) (guardrail.Result, error) {
		seen = in.Output
		in.Output.Tags["k"] = "changed"
		in.Output.City = "changed"
		return guardrail.Result{Info: in.Output.TempC}, nil
	})
	other := outputGuard(t, "observer", func(_ context.Context, in guardrail.OutputData[*forecast]) (guardrail.Result, error) {
		if in.Output == seen || in.Output.City != "Oslo" {
			t.Error("guardrails share a value")
		}
		return guardrail.Result{}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(ot), agent.WithOutputGuardrails(g, other))
	text := `{"city":"Oslo","temp_c":3,"tags":{"k":"v"}}`
	res, err := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse(text))))).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	v, _ := agent.FinalOutputAs[*forecast](res)
	if v == seen || v.City != "Oslo" || v.Tags["k"] != "v" {
		t.Fatalf("result affected by guardrail: %+v", v)
	}
	if len(res.Guardrails.Output) != 2 || res.Guardrails.Output[0].Result.Info != 3.0 || res.Guardrails.Input != nil {
		t.Fatalf("report = %+v", res.Guardrails)
	}
}

func TestOutputGuardrailSkippedOnInvalidStructuredAnswer(t *testing.T) {
	called := false
	g := outputGuard(t, "g", func(context.Context, guardrail.OutputData[forecast]) (guardrail.Result, error) {
		called = true
		return guardrail.Result{}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(mustWeatherOut(t)), agent.WithOutputGuardrails(g))
	_, err := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("nope"))))).Run(context.Background(), a, items.UserMessage("q"))
	if !errors.Is(err, output.ErrInvalidFinal) || called {
		t.Fatalf("err %v called %v", err, called)
	}
}

func TestOutputGuardrailFirstTripwireWins(t *testing.T) {
	var calls []string
	mk := func(name string) *guardrail.Output {
		return outputGuard(t, name, func(context.Context, guardrail.OutputData[any]) (guardrail.Result, error) {
			calls = append(calls, name)
			return guardrail.Result{TripwireTriggered: true}, nil
		})
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(mk("first"), mk("second")))
	_, err := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("x"))))).Run(context.Background(), a, items.UserMessage("q"))
	_ = wantTripwire(t, err, guardrail.KindOutput, "first", a.ID())
	if strings.Join(calls, ",") != "first" {
		t.Fatalf("calls %v", calls)
	}
}

func TestOutputGuardrailFailureAndCancellation(t *testing.T) {
	boom := errors.New("boom")
	g := outputGuard(t, "g", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, boom
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(g))
	_, err := mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("x"))))).Run(context.Background(), a, items.UserMessage("q"))
	var ge *guardrail.Error
	if !errors.As(err, &ge) || ge.Kind != guardrail.KindOutput || !errors.Is(err, boom) {
		t.Fatalf("err %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	slow := outputGuard(t, "slow", func(ctx context.Context, _ guardrail.OutputData[string]) (guardrail.Result, error) {
		cancel()
		<-ctx.Done()
		return guardrail.Result{TripwireTriggered: true}, nil
	})
	b := mustAgent(t, "B", agent.WithModel("m"), agent.WithOutputGuardrails(slow))
	_, err = mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("x"))))).Run(ctx, b, items.UserMessage("q"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, guardrail.ErrTripwire) {
		t.Fatalf("cancel err %v", err)
	}
}

func TestControlledCompletionMustRunOutputGuardrails(t *testing.T) {
	g := outputGuard(t, "g", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	r := mustRunner(t, WithProvider(faketest.New()))
	step, _ := scriptedSteps(stepResult{kind: stepCompleted, output: "x"})
	_, err := r.runLoop(context.Background(), r.newRootState(mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(g)), "q"), step, noTools)
	if !errors.Is(err, ErrInvalidStep) {
		t.Fatalf("err %v", err)
	}
}

// --- 3.3 parallel input guardrails ---

func TestParallelTripwireCancelsInFlightModel(t *testing.T) {
	started := make(chan struct{})
	var modelErr error
	fake := faketest.NewFunc(func(ctx context.Context, _ model.Request) (model.Response, error) {
		close(started)
		<-ctx.Done()
		modelErr = ctx.Err()
		return model.Response{}, ctx.Err()
	})
	g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		<-started
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g))
	r := mustRunner(t, WithProvider(fake))
	state := r.newRootState(a, "q")
	_, err := r.run(context.Background(), state)
	_ = wantTripwire(t, err, guardrail.KindInput, "par", a.ID())
	if !errors.Is(modelErr, context.Canceled) || state.budget.turns != 1 {
		t.Fatalf("model ctx err %v, turns %d", modelErr, state.budget.turns)
	}
	assertNoLeftoverGoroutines(t)
}

func TestParallelTripwireAfterToolCallResponse(t *testing.T) {
	returned := make(chan struct{})
	fake := faketest.New(faketest.Response{
		Response:     faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "count", Arguments: json.RawMessage(`{}`)}),
		BeforeReturn: func() { close(returned) },
	})
	var n atomic.Int32
	g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		<-returned
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "count", &n)), agent.WithInputGuardrails(g))
	r := mustRunner(t, WithProvider(fake))
	state := r.newRootState(a, "q")
	_, err := r.run(context.Background(), state)
	_ = wantTripwire(t, err, guardrail.KindInput, "par", a.ID())
	if n.Load() != 0 || kinds(state.items) != "u:q" {
		t.Fatalf("tool ran %d, items %s", n.Load(), kinds(state.items))
	}
	assertNoLeftoverGoroutines(t)
}

func TestParallelPassMatchesBlocking(t *testing.T) {
	run := func(opts ...guardrail.InputOption) (*agent.Result, []model.Request) {
		fake := faketest.New(noopCall("1"), resp(faketest.TextResponse("done")))
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")), agent.WithInputGuardrails(passInput(t, "g", "i", opts...)))
		res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
		if err != nil {
			t.Fatal(err)
		}
		return res, fake.Requests()
	}
	pres, preqs := run(guardrail.WithParallel())
	bres, breqs := run()
	// The two Agents have different generated IDs; compare everything else.
	strip := func(r *guardrail.Report) []guardrail.Outcome {
		out := slices.Clone(r.Input)
		for i := range out {
			out[i].AgentID = ""
		}
		return out
	}
	if !reflect.DeepEqual(preqs, breqs) || pres.Turns != bres.Turns || !reflect.DeepEqual(strip(pres.Guardrails), strip(bres.Guardrails)) {
		t.Fatalf("parallel %+v vs blocking %+v", pres, bres)
	}
	assertNoLeftoverGoroutines(t)
}

func TestParallelErrorPrecedence(t *testing.T) {
	provErr := errors.New("provider down")
	boom := errors.New("guardrail broke")
	cases := []struct {
		name  string
		model func(ctx context.Context) (model.Response, error)
		guard func() (guardrail.Result, error)
		agent []agent.Option
		check func(error) bool
	}{
		{"tripwire beats provider error",
			func(context.Context) (model.Response, error) { return model.Response{}, provErr },
			func() (guardrail.Result, error) { return guardrail.Result{TripwireTriggered: true}, nil }, nil,
			func(err error) bool { return errors.Is(err, guardrail.ErrInputTripwire) && !errors.Is(err, provErr) }},
		{"guardrail error beats invalid structured answer",
			func(context.Context) (model.Response, error) { return faketest.TextResponse("not json"), nil },
			func() (guardrail.Result, error) { return guardrail.Result{}, boom },
			[]agent.Option{agent.WithOutputType(mustWeatherOut(t))},
			func(err error) bool { return errors.Is(err, boom) && !errors.Is(err, output.ErrInvalidFinal) }},
		{"provider error when guardrails pass",
			func(context.Context) (model.Response, error) { return model.Response{}, provErr },
			func() (guardrail.Result, error) { return guardrail.Result{}, nil }, nil,
			func(err error) bool { return errors.Is(err, provErr) }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			returned := make(chan struct{})
			fake := faketest.NewFunc(func(ctx context.Context, _ model.Request) (model.Response, error) {
				defer close(returned)
				return c.model(ctx)
			})
			g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
				<-returned
				return c.guard()
			}, guardrail.WithParallel())
			a := mustAgent(t, "A", append([]agent.Option{agent.WithModel("m"), agent.WithInputGuardrails(g)}, c.agent...)...)
			_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
			if !c.check(err) {
				t.Fatalf("err = %v", err)
			}
		})
	}
	assertNoLeftoverGoroutines(t)
}

func TestBlockingRunsBeforeParallel(t *testing.T) {
	var mu sync.Mutex
	var order []string
	rec := func(s string) {
		mu.Lock()
		order = append(order, s)
		mu.Unlock()
	}
	b := inputGuard(t, "b", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		rec("b")
		return guardrail.Result{}, nil
	})
	p := inputGuard(t, "p", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		rec("p")
		return guardrail.Result{}, nil
	},
		guardrail.WithParallel())
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		rec("m")
		return faketest.TextResponse("x"), nil
	})
	// Register the parallel guardrail first: blocking ones still run first.
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(p, b))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if len(order) != 3 || order[0] != "b" {
		t.Fatalf("order %v", order)
	}
	if g := res.Guardrails.Input; len(g) != 2 || g[0].Guardrail != "b" || g[1].Guardrail != "p" {
		t.Fatalf("report %+v", g)
	}
	assertNoLeftoverGoroutines(t)
}

func TestParallelRootCancellationWins(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	returned := make(chan struct{})
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		cancel()
		close(returned)
		return faketest.TextResponse("x"), nil
	})
	g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		<-returned
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	_, err := mustRunner(t, WithProvider(fake)).Run(ctx, mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g)), items.UserMessage("q"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, guardrail.ErrTripwire) {
		t.Fatalf("err = %v", err)
	}
	assertNoLeftoverGoroutines(t)
}

func TestParallelGuardrailPanicJoined(t *testing.T) {
	g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) { panic("x") }, guardrail.WithParallel())
	fake := faketest.New(resp(faketest.TextResponse("x")))
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g)), items.UserMessage("q"))
	if !errors.Is(err, guardrail.ErrFailed) {
		t.Fatalf("err = %v", err)
	}
	assertNoLeftoverGoroutines(t)
}

// --- 3.4 handoffs ---

func TestGuardrailsAcrossHandoff(t *testing.T) {
	var calls []string
	in := func(name string) *guardrail.Input {
		return inputGuard(t, name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
			calls = append(calls, name)
			return guardrail.Result{}, nil
		})
	}
	out := func(name string, trip bool) *guardrail.Output {
		return outputGuard(t, name, func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
			calls = append(calls, name)
			return guardrail.Result{TripwireTriggered: trip}, nil
		})
	}
	script := func() *faketest.Provider {
		return faketest.New(
			resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_b", Arguments: json.RawMessage(`{}`)})),
			resp(faketest.TextResponse("from B")),
		)
	}
	b := mustAgent(t, "B", agent.WithModel("m-B"), agent.WithInputGuardrails(in("GB")), agent.WithOutputGuardrails(out("OB", false)))
	a := mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithInputGuardrails(in("GA")), agent.WithOutputGuardrails(out("OA", false)))
	res, err := mustRunner(t, WithProvider(script())).Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(calls, ",") != "GA,OB" || res.LastAgent != b {
		t.Fatalf("calls %v", calls)
	}
	plainB := mustAgent(t, "B", agent.WithModel("m-B"))
	plain, err := mustRunner(t, WithProvider(script())).Run(context.Background(), mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(plainB))), items.UserMessage("q"))
	if err != nil || plain.Turns != res.Turns || plain.RootTurns != res.RootTurns {
		t.Fatalf("turns differ: %v %+v", err, plain)
	}

	tb := mustAgent(t, "B", agent.WithModel("m-B"), agent.WithOutputGuardrails(out("OBtrip", true)))
	ta := mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(tb)))
	_, err = mustRunner(t, WithProvider(script())).Run(context.Background(), ta, items.UserMessage("q"))
	_ = wantTripwire(t, err, guardrail.KindOutput, "OBtrip", tb.ID())
}

// --- 4.1 AgentTools ---

func TestNestedGuardrails(t *testing.T) {
	var childSaw string
	childIn := inputGuard(t, "child_in", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		childSaw = in.Input
		return guardrail.Result{}, nil
	})
	var parentOut int
	po := outputGuard(t, "parent_out", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		parentOut++
		return guardrail.Result{}, nil
	})
	child := mustAgent(t, "C", agent.WithModel("m-C"), agent.WithInputGuardrails(childIn))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)),
		agent.WithInputGuardrails(passInput(t, "parent_in", nil)), agent.WithOutputGuardrails(po))
	fake := faketest.New(agentToolCall("1", "child task"), resp(faketest.TextResponse("child answer")), resp(faketest.TextResponse("done")))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("root task"))
	if err != nil {
		t.Fatal(err)
	}
	if childSaw != "child task" || parentOut != 1 {
		t.Fatalf("child saw %q, parent output evaluations %d", childSaw, parentOut)
	}
	if g := res.Guardrails; len(g.Input) != 1 || g.Input[0].Guardrail != "parent_in" || len(g.Output) != 1 {
		t.Fatalf("root report %+v", g)
	}
}

func TestNestedTripwireAndPolicy(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("m-C"), agent.WithOutputGuardrails(outputGuard(t, "child_out",
		func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
			return guardrail.Result{TripwireTriggered: true, Info: "SECRET-INFO"}, nil
		})))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))

	fake := faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse("child answer")))
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("q"))
	if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, guardrail.ErrTripwire) || !errors.Is(err, guardrail.ErrOutputTripwire) {
		t.Fatalf("abort: %v", err)
	}

	fake = faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse("child answer")), resp(faketest.TextResponse("recovered")))
	res, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), parent, items.UserMessage("q"))
	if err != nil || res.FinalOutput != "recovered" {
		t.Fatalf("as result: %v %v", res, err)
	}
	r := lastToolResult(t, fake.Requests()[2])
	if !r.IsError || r.CallID != "1" || strings.Contains(r.Output, "child_out") || strings.Contains(r.Output, "SECRET") {
		t.Fatalf("tool result %+v", r)
	}

	// An input tripwire under the report policy also becomes a generic result.
	tripChild := mustAgent(t, "C", agent.WithModel("m-C"), agent.WithInputGuardrails(tripInput(t, "child_in", nil)))
	tp := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, tripChild)))
	fake = faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse("recovered")))
	if _, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), tp, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	if r := lastToolResult(t, fake.Requests()[1]); !r.IsError || fake.Calls() != 2 {
		t.Fatalf("input tripwire result %+v, calls %d", r, fake.Calls())
	}
}

func TestNestedParallelTripwireCountsTurn(t *testing.T) {
	childStarted := make(chan struct{})
	fake := faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		switch req.Model {
		case "m-C":
			close(childStarted)
			<-ctx.Done()
			return model.Response{}, ctx.Err()
		default:
			if len(req.Items) == 1 {
				args, _ := json.Marshal(map[string]string{"input": "x"})
				return faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "c", Arguments: args}), nil
			}
			return faketest.TextResponse("recovered"), nil
		}
	})
	g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		<-childStarted
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	child := mustAgent(t, "C", agent.WithModel("m-C"), agent.WithInputGuardrails(g))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))
	res, err := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), parent, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if res.Turns != 3 || res.RootTurns != 2 {
		t.Fatalf("turns %d root %d", res.Turns, res.RootTurns)
	}
	assertNoLeftoverGoroutines(t)
}

func TestGuardedChildBudgetStaysFatal(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("m-C"), agent.WithInputGuardrails(passInput(t, "g", nil)),
		agent.WithOutputGuardrails(outputGuard(t, "o", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
			return guardrail.Result{}, nil
		})))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := faketest.New(agentToolCall("1", "x"), resp(faketest.TextResponse("never")))
	_, err := mustRunner(t, WithProvider(fake), WithMaxTotalTurns(1), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})).Run(context.Background(), parent, items.UserMessage("q"))
	if !errors.Is(err, ErrTotalTurnsExceeded) {
		t.Fatalf("err = %v", err)
	}
}

// --- 5.1 streaming ---

func TestStreamBlockingInputTripwire(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("a", "b"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(tripInput(t, "g", nil)))
	st := mustStream(t, mustRunner(t, WithProvider(f)), a, "q")
	evs := collect(st)
	assertOrder(t, evs, "agent:A", "finished:error")
	if _, err := st.Result(); !errors.Is(err, guardrail.ErrInputTripwire) {
		t.Fatalf("err %v", err)
	}
}

func TestStreamOutputTripwireAfterDeltas(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("ru", "de"))
	g := outputGuard(t, "tone", func(_ context.Context, in guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: in.Text == "rude"}, nil
	})
	st := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(g)), "q")
	assertOrder(t, collect(st), "agent:A", "raw:ru", "raw:de", "finished:error")
	if _, err := st.Result(); !errors.Is(err, guardrail.ErrOutputTripwire) {
		t.Fatalf("err %v", err)
	}
}

func TestStreamParallelInputTripwireAfterDeltas(t *testing.T) {
	delivered := make(chan struct{})
	var once sync.Once
	f := faketest.NewStreaming(faketest.Stream{
		Deltas:   faketest.TextDeltas("x"),
		Response: faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "noop", Arguments: json.RawMessage(`{}`)}),
	})
	g := inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		<-delivered
		return guardrail.Result{TripwireTriggered: true}, nil
	}, guardrail.WithParallel())
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")), agent.WithInputGuardrails(g))
	st := mustStream(t, mustRunner(t, WithProvider(f)), a, "q")
	var evs []StreamEvent
	for ev := range st.Events() {
		evs = append(evs, ev)
		if _, ok := ev.(RawModelEvent); ok {
			once.Do(func() { close(delivered) })
		}
	}
	assertOrder(t, evs, "agent:A", "raw:x", "finished:error")
	if _, err := st.Result(); !errors.Is(err, guardrail.ErrInputTripwire) {
		t.Fatalf("err %v", err)
	}
	assertNoLeftoverGoroutines(t)
}

func TestStreamGuardrailsPassReportOnFinished(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("o", "k"))
	g := outputGuard(t, "o", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{Info: "fine"}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(passInput(t, "i", nil)), agent.WithOutputGuardrails(g))
	evs := collect(mustStream(t, mustRunner(t, WithProvider(f)), a, "q"))
	assertOrder(t, evs, "agent:A", "raw:o", "raw:k", "item:message_output_created:ok", "finished:ok")
	fin := evs[len(evs)-1].(RunFinishedEvent)
	if fin.Result.Guardrails == nil || fin.Result.Guardrails.Output[0].Result.Info != "fine" {
		t.Fatalf("report %+v", fin.Result.Guardrails)
	}
}

func TestStreamBreakDuringParallelGuardrail(t *testing.T) {
	release := make(chan struct{})
	var guardCtxErr atomic.Value
	f := faketest.NewStreaming(faketest.TextStream("a", "b"))
	g := inputGuard(t, "par", func(ctx context.Context, _ guardrail.InputData) (guardrail.Result, error) {
		select {
		case <-ctx.Done():
			guardCtxErr.Store(ctx.Err())
		case <-release:
		}
		return guardrail.Result{}, nil
	}, guardrail.WithParallel())
	st := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(g)), "q")
	for ev := range st.Events() {
		if _, ok := ev.(RawModelEvent); ok {
			break
		}
	}
	if err, _ := guardCtxErr.Load().(error); !errors.Is(err, context.Canceled) {
		t.Fatalf("guardrail context not cancelled before Events returned: %v", err)
	}
	if _, err := st.Result(); !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("err %v", err)
	}
	close(release)
	assertNoLeftoverGoroutines(t)
}

// --- 5.2 sessions ---

func TestSessionGuardrailRejectionsPersistNothing(t *testing.T) {
	var n atomic.Int32
	trippingOut := func() *guardrail.Output {
		return outputGuard(t, "o", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
			return guardrail.Result{TripwireTriggered: true}, nil
		})
	}
	parallelTrip := func(after chan struct{}) *guardrail.Input {
		return inputGuard(t, "par", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
			<-after
			return guardrail.Result{TripwireTriggered: true}, nil
		}, guardrail.WithParallel())
	}
	cases := []struct {
		name  string
		setup func() (*agent.Agent, model.Provider, context.Context)
		want  error
	}{
		{"blocking input", func() (*agent.Agent, model.Provider, context.Context) {
			return mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(tripInput(t, "g", nil))),
				faketest.New(resp(faketest.TextResponse("x"))), context.Background()
		}, guardrail.ErrInputTripwire},
		{"parallel input after response", func() (*agent.Agent, model.Provider, context.Context) {
			returned := make(chan struct{})
			p := faketest.New(faketest.Response{Response: faketest.TextResponse("x"), BeforeReturn: func() { close(returned) }})
			return mustAgent(t, "A", agent.WithModel("m"), agent.WithInputGuardrails(parallelTrip(returned))), p, context.Background()
		}, guardrail.ErrInputTripwire},
		{"output after tool", func() (*agent.Agent, model.Provider, context.Context) {
			p := faketest.New(resp(faketest.CallsResponse(items.FunctionCall{ID: "1", Name: "count", Arguments: json.RawMessage(`{}`)})), resp(faketest.TextResponse("x")))
			return mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "count", &n)), agent.WithOutputGuardrails(trippingOut())), p, context.Background()
		}, guardrail.ErrOutputTripwire},
		{"output after tool, streaming", nil, guardrail.ErrOutputTripwire},
		{"cancelled during output guardrail", func() (*agent.Agent, model.Provider, context.Context) {
			ctx, cancel := context.WithCancel(context.Background())
			g := outputGuard(t, "slow", func(ctx context.Context, _ guardrail.OutputData[string]) (guardrail.Result, error) {
				cancel()
				<-ctx.Done()
				return guardrail.Result{}, ctx.Err()
			})
			return mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(g)), faketest.New(resp(faketest.TextResponse("x"))), ctx
		}, context.Canceled},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			sess := session.NewMemory()
			var err error
			if c.setup == nil {
				f := faketest.NewStreaming(
					faketest.CallsStream(items.FunctionCall{ID: "1", Name: "count", Arguments: json.RawMessage(`{}`)}),
					faketest.TextStream("x"))
				a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "count", &n)), agent.WithOutputGuardrails(trippingOut()))
				st := mustSessionStream(t, mustRunner(t, WithProvider(f)), sess, a, "q")
				collect(st)
				_, err = st.Result()
			} else {
				a, p, ctx := c.setup()
				_, err = mustRunner(t, WithProvider(p)).Run(ctx, a, items.UserMessage("q"), WithSession(sess))
			}
			if !errors.Is(err, c.want) {
				t.Fatalf("err = %v", err)
			}
			if h := loadAll(t, sess); len(h.Items) != 0 || h.Version != 0 {
				t.Fatalf("session = %s v%d", kinds(h.Items), h.Version)
			}
		})
	}
	if n.Load() != 2 {
		t.Fatalf("tool side effects = %d, want 2 (not rolled back)", n.Load())
	}
	assertNoLeftoverGoroutines(t)
}

func TestSessionCommitFollowsOutputGuardrail(t *testing.T) {
	sess := session.NewMemory()
	var sawEmpty bool
	g := outputGuard(t, "o", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		sawEmpty = len(loadAll(t, sess).Items) == 0
		return guardrail.Result{}, nil
	})
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(g))
	if _, err := runSession(t, mustRunner(t, WithProvider(faketest.New(resp(faketest.TextResponse("ok"))))), sess, a, "q"); err != nil {
		t.Fatal(err)
	}
	if !sawEmpty || kinds(loadAll(t, sess).Items) != "u:q a:ok" {
		t.Fatalf("sawEmpty %v, session %s", sawEmpty, kinds(loadAll(t, sess).Items))
	}
}

type runNamedMap map[string]string

type runNamedCity struct {
	City string `json:"city"`
}

// TestOutputGuardrailNamedTypeOfUnnamedOutput runs Agents whose output type
// is unnamed with guardrails declared for a named type of the same
// underlying type: agent.New accepts them by assignability, and the Run
// passes them the decoded value under the same rule.
func TestOutputGuardrailNamedTypeOfUnnamedOutput(t *testing.T) {
	obj := json.RawMessage(`{"type":"object"}`)
	mapType, err := output.TypeOf[map[string]string](obj)
	if err != nil {
		t.Fatal(err)
	}
	structType, err := output.TypeOf[struct {
		City string `json:"city"`
	}](obj)
	if err != nil {
		t.Fatal(err)
	}
	var gotMap runNamedMap
	gm := outputGuard(t, "named_map", func(_ context.Context, in guardrail.OutputData[runNamedMap]) (guardrail.Result, error) {
		gotMap = in.Output
		return guardrail.Result{}, nil
	})
	var gotCity runNamedCity
	gs := outputGuard(t, "named_struct", func(_ context.Context, in guardrail.OutputData[runNamedCity]) (guardrail.Result, error) {
		gotCity = in.Output
		return guardrail.Result{}, nil
	})
	for _, tc := range []struct {
		name  string
		agent *agent.Agent
		check func() bool
	}{
		{"map", mustAgent(t, "M", agent.WithModel("m"), agent.WithOutputType(mapType), agent.WithOutputGuardrails(gm)), func() bool { return gotMap["city"] == "Oslo" }},
		{"struct", mustAgent(t, "S", agent.WithModel("m"), agent.WithOutputType(structType), agent.WithOutputGuardrails(gs)), func() bool { return gotCity.City == "Oslo" }},
	} {
		if _, err := runWith(t, faketest.New(text(`{"city":"Oslo"}`)), tc.agent, "hi"); err != nil || !tc.check() {
			t.Errorf("%s: err=%v map=%v struct=%+v", tc.name, err, gotMap, gotCity)
		}
	}
}
