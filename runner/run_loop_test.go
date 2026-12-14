package runner

import (
	"context"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
)

func TestValidateStep(t *testing.T) {
	tests := []struct {
		step stepResult
		ok   bool
	}{
		{stepResult{kind: stepCompleted, output: "x"}, true},
		{stepResult{kind: stepCompleted}, true},
		{contStep, true},
		{stepResult{kind: stepContinue}, false},
		{stepResult{kind: stepCompleted, calls: contStep.calls}, false},
		{stepResult{kind: stepContinue, output: "x", calls: contStep.calls}, false},
		{stepResult{kind: stepHandoff}, false},
		{stepResult{kind: stepKind(200)}, false},
		{stepResult{}, false},
	}
	for _, tt := range tests {
		err := validateStep(tt.step)
		if tt.ok && err != nil {
			t.Errorf("%+v: unexpected error %v", tt.step, err)
		}
		if !tt.ok && !errors.Is(err, ErrInvalidStep) {
			t.Errorf("%+v: err = %v, want ErrInvalidStep", tt.step, err)
		}
	}
}

// contStep is a valid continue transition; noTools stands in for tool
// execution so these tests exercise only the loop's own logic.
var contStep = stepResult{kind: stepContinue, calls: []items.FunctionCall{{ID: "c", Name: "t", Arguments: []byte(`{}`)}}}

func noTools(context.Context, *runState, stepResult) (toolsOutcome, error) {
	return toolsOutcome{}, nil
}

// scriptedSteps returns a controlled step function and a call counter.
func scriptedSteps(steps ...stepResult) (stepFunc, *int) {
	calls := 0
	return func(_ context.Context, state *runState) (stepResult, error) {
		if err := state.budget.admitModelTurn(state); err != nil {
			return stepResult{}, err
		}
		s := steps[calls]
		calls++
		return s, nil
	}, &calls
}

func loopRunner(t *testing.T, maxTurns int) *Runner {
	t.Helper()
	return mustRunner(t, WithProvider(faketest.New()), WithMaxTurns(maxTurns))
}

func TestLoopMaxTurnsOneAllowsFirstInvocation(t *testing.T) {
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake), WithMaxTurns(1))
	res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if err != nil || res.Turns != 1 || fake.Calls() != 1 {
		t.Fatalf("res = %+v, err = %v, calls = %d", res, err, fake.Calls())
	}
}

func TestLoopExhaustedTurnBudget(t *testing.T) {
	r := loopRunner(t, 2)
	step, calls := scriptedSteps(
		contStep,
		contStep,
		stepResult{kind: stepCompleted, output: "never"},
	)
	s := r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "hi")
	res, err := r.runLoop(context.Background(), s, step, noTools)
	if !errors.Is(err, ErrMaxTurnsExceeded) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if *calls != 2 {
		t.Fatalf("step invoked %d times, want 2 (no invocation past budget)", *calls)
	}
	if s.turn != 2 {
		t.Fatalf("turn = %d", s.turn)
	}
}

func TestLoopContinueThenComplete(t *testing.T) {
	r := loopRunner(t, 3)
	step, calls := scriptedSteps(
		contStep,
		stepResult{kind: stepCompleted, output: "done"},
	)
	a := mustAgent(t, "a", agent.WithModel("m"))
	res, err := r.runLoop(context.Background(), r.newRootState(a, "hi"), step, noTools)
	if err != nil {
		t.Fatal(err)
	}
	requireTextResult(t, res, "done", a, 2)
	if *calls != 2 {
		t.Fatalf("calls = %d", *calls)
	}
}

func TestLoopRejectsUnsupportedTransitions(t *testing.T) {
	for _, k := range []stepKind{0, stepHandoff, stepKind(99)} {
		r := loopRunner(t, 5)
		step, calls := scriptedSteps(stepResult{kind: k}, stepResult{kind: stepCompleted})
		s := r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "hi")
		res, err := r.runLoop(context.Background(), s, step, noTools)
		if !errors.Is(err, ErrInvalidStep) || res != nil {
			t.Fatalf("%s: res = %v, err = %v", k, res, err)
		}
		if *calls != 1 {
			t.Fatalf("%s: loop continued after invalid transition", k)
		}
		if s.turn != 1 {
			t.Fatalf("%s: invalid response must consume a started turn (turn = %d)", k, s.turn)
		}
	}
}

func TestLoopChecksContextBeforeEachTurn(t *testing.T) {
	r := loopRunner(t, 5)
	ctx, cancel := context.WithCancel(context.Background())
	calls := 0
	step := func(context.Context, *runState) (stepResult, error) {
		calls++
		cancel()
		return contStep, nil
	}
	res, err := r.runLoop(ctx, r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "hi"), step, noTools)
	if !errors.Is(err, context.Canceled) || res != nil || calls != 1 {
		t.Fatalf("res = %v, err = %v, calls = %d", res, err, calls)
	}
}

func TestLoopStepErrorNotCountedAndPropagated(t *testing.T) {
	r := loopRunner(t, 5)
	want := errors.New("step failed")
	s := r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "hi")
	res, err := r.runLoop(context.Background(), s, func(context.Context, *runState) (stepResult, error) {
		return stepResult{}, want
	}, noTools)
	if !errors.Is(err, want) || res != nil || s.turn != 0 {
		t.Fatalf("res = %v, err = %v, turn = %d", res, err, s.turn)
	}
}
