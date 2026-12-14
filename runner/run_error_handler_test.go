package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// handleWith returns a handler that records its input and answers output.
func handleWith(output string, got *[]RecoveryInput) RecoveryHandler {
	return func(_ context.Context, in RecoveryInput) (RecoveryDecision, error) {
		*got = append(*got, in)
		return RecoveryDecision{Recover: true, Output: output}, nil
	}
}

// loopingProvider answers n requests, each with a call to the noop tool.
func loopingProvider(n int) *faketest.Provider {
	script := make([]faketest.Response, n)
	for i := range script {
		script[i] = calls(hcall("c"+string(rune('a'+i)), "noop"))
	}
	return faketest.New(script...)
}

func TestRecoveryHandlerMaxTurnsConfiguration(t *testing.T) {
	p := faketest.New()
	h := handleWith("x", new([]RecoveryInput))
	for name, opts := range map[string][]Option{
		"nil":   {WithRecoveryHandler(nil)},
		"twice": {WithRecoveryHandler(h), WithRecoveryHandler(h)},
	} {
		if _, err := New(append([]Option{WithProvider(p)}, opts...)...); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestRecoveryHandlerErrorContract(t *testing.T) {
	cause := errors.New("handler broke")
	exhausted := errors.Join(ErrMaxTurnsExceeded)
	var err error = &RecoveryHandlerError{Err: cause, Cause: exhausted}
	if !errors.Is(err, ErrRecoveryHandler) || !errors.Is(err, cause) || !errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("err = %v", err)
	}
	if msg := (&RecoveryHandlerError{}).Error(); !strings.Contains(msg, "panicked") {
		t.Fatalf("message = %q", msg)
	}
}

func TestRecoveryHandlerMaxTurnsRootLimit(t *testing.T) {
	for name, opt := range map[string]Option{"root": WithMaxTurns(2), "total": WithMaxTotalTurns(2)} {
		var got []RecoveryInput
		a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")))
		fake := loopingProvider(5)
		r := mustRunner(t, WithProvider(fake), WithMaxTurns(5), opt, WithRecoveryHandler(handleWith("Sorry, out of steps", &got)))
		res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if res.FinalOutput != "Sorry, out of steps" || !errors.Is(res.Recovered, ErrMaxTurnsExceeded) || res.Turns != 2 || res.LastResponseID != "" ||
			res.FinalItem.Text != "Sorry, out of steps" || fake.Calls() != 2 {
			t.Fatalf("%s: res = %+v", name, res)
		}
		if len(got) != 1 || got[0].Execution.Agent != a.Info() || got[0].Execution.Depth != 0 || got[0].Turns != 2 || got[0].RootTurns != 2 ||
			!errors.Is(got[0].Cause, ErrMaxTurnsExceeded) {
			t.Fatalf("%s: handler input = %+v", name, got)
		}
		if name == "total" && !errors.Is(got[0].Cause, ErrTotalTurnsExceeded) {
			t.Fatalf("total: err = %v", got[0].Cause)
		}
		// The history holds every call with its result, then the answer.
		if _, err := validateHistory(got[0].History, ErrInvalidInput, ""); err != nil || len(got[0].History) != 5 {
			t.Fatalf("%s: history = %+v, err = %v", name, got[0].History, err)
		}
		h := res.History()
		if len(h) != 6 || h[5].Kind != items.ItemAssistant {
			t.Fatalf("%s: result history = %+v", name, h)
		}
	}
}

func TestRecoveryHandlerMaxTurnsDeclinesAndFails(t *testing.T) {
	cause := errors.New("handler broke")
	for name, h := range map[string]RecoveryHandler{
		"decline": func(_ context.Context, in RecoveryInput) (RecoveryDecision, error) {
			in.History[0].Text = "mutated"
			return RecoveryDecision{}, nil
		},
		"error": func(context.Context, RecoveryInput) (RecoveryDecision, error) { return RecoveryDecision{}, cause },
		"panic": func(context.Context, RecoveryInput) (RecoveryDecision, error) { panic("secret value") },
	} {
		a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")))
		r := mustRunner(t, WithProvider(loopingProvider(3)), WithMaxTurns(1), WithRecoveryHandler(h))
		sess := session.NewMemory()
		_, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(sess))
		if !errors.Is(err, ErrMaxTurnsExceeded) || strings.Contains(err.Error(), "secret") {
			t.Fatalf("%s: err = %v", name, err)
		}
		if got := errors.Is(err, ErrRecoveryHandler); got != (name != "decline") {
			t.Fatalf("%s: handler error = %v", name, err)
		}
		if name == "error" && !errors.Is(err, cause) {
			t.Fatalf("error: cause lost: %v", err)
		}
		if hist, _ := sess.Load(context.Background()); len(hist.Items) != 0 {
			t.Fatalf("%s: session = %+v", name, hist.Items)
		}
	}
}

func TestRecoveryHandlerMaxTurnsCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	h := func(context.Context, RecoveryInput) (RecoveryDecision, error) {
		cancel()
		return RecoveryDecision{Recover: true, Output: "x"}, nil
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")))
	_, err := mustRunner(t, WithProvider(loopingProvider(3)), WithMaxTurns(1), WithRecoveryHandler(h)).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
}

func TestRecoveryHandlerMaxTurnsNotCalled(t *testing.T) {
	var got []RecoveryInput
	h := WithRecoveryHandler(handleWith("x", &got))

	// Total-limit exhaustion inside a nested execution.
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(mustTool(t, "noop")))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "c", "task")), text("never")},
		"c": {calls(hcall("x", "noop")), calls(hcall("y", "noop")), text("never")},
	})
	if _, err := runWith(t, fake, parent, "hi", WithMaxTotalTurns(3), h); !errors.Is(err, ErrTotalTurnsExceeded) {
		t.Fatalf("nested: err = %v", err)
	}

	// Tool-call limit.
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")))
	if _, err := runWith(t, loopingProvider(3), a, "hi", WithMaxToolCalls(1), h); !errors.Is(err, ErrToolCallBudgetExceeded) {
		t.Fatalf("tool calls: err = %v", err)
	}

	// Depth limit.
	grand := mustAgent(t, "G", agent.WithModel("g"))
	mid := mustAgent(t, "C", agent.WithModel("c"), agent.WithAgentTools(mustAgentTool(t, grand)))
	top := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, mid)))
	fake = routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "c", "task")), text("never")},
		"c": {calls(atcall("2", "g", "sub")), text("never")},
	})
	if _, err := runWith(t, fake, top, "hi", WithMaxAgentToolDepth(1), h); !errors.Is(err, ErrAgentToolDepthExceeded) {
		t.Fatalf("depth: err = %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("handler called %d time(s)", len(got))
	}
}

func TestRecoveryHandlerMaxTurnsCompletionPath(t *testing.T) {
	ot, err := output.TypeOf[map[string]any](json.RawMessage(`{"type":"object"}`))
	if err != nil {
		t.Fatal(err)
	}
	var got []RecoveryInput
	structured := mustAgent(t, "s", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")), agent.WithOutputType(ot))
	sess := session.NewMemory()
	r := mustRunner(t, WithProvider(loopingProvider(3)), WithMaxTurns(1), WithRecoveryHandler(handleWith("not json", &got)))
	if _, err := r.Run(context.Background(), structured, items.UserMessage("hi"), WithSession(sess)); !errors.Is(err, output.ErrInvalidFinal) {
		t.Fatalf("structured: err = %v", err)
	}
	if hist, _ := sess.Load(context.Background()); len(hist.Items) != 0 {
		t.Fatalf("structured: session = %+v", hist.Items)
	}

	// Agent and Runner output guardrails both check the handler's answer.
	var log []string
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")), agent.WithOutputGuardrails(recordingOut(t, "a_out", &log, false)))
	r = mustRunner(t, WithProvider(loopingProvider(3)), WithMaxTurns(1), WithRecoveryHandler(handleWith("ok", &got)),
		WithRunOutputGuardrails(recordingOut(t, "r_out", &log, true)))
	_, err = r.Run(context.Background(), a, items.UserMessage("hi"))
	_ = wantTripwire(t, err, guardrail.KindOutput, "r_out", a.ID())
	if strings.Join(log, ",") != "a_out,r_out" {
		t.Fatalf("guardrails = %v", log)
	}

	// A Session-backed Run commits its items and the handler's answer.
	sess = session.NewMemory()
	r = mustRunner(t, WithProvider(loopingProvider(3)), WithMaxTurns(1), WithRecoveryHandler(handleWith("Sorry", &got)))
	if _, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop"))), items.UserMessage("hi"), WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	hist, _ := sess.Load(context.Background())
	if n := len(hist.Items); n != 4 || hist.Items[0].Text != "hi" || hist.Items[n-1].Kind != items.ItemAssistant || hist.Items[n-1].Text != "Sorry" {
		t.Fatalf("session = %+v", hist.Items)
	}
}

func TestRecoveryHandlerMaxTurnsStreaming(t *testing.T) {
	var got []RecoveryInput
	f := faketest.NewStreaming(faketest.CallsStream(hcall("c1", "noop")))
	r := mustRunner(t, WithProvider(f), WithMaxTurns(1), WithRecoveryHandler(handleWith("Sorry", &got)))
	st := mustStream(t, r, mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop"))), "q")
	evs := describe(collect(st))
	if n := len(evs); n < 2 || evs[n-2] != "item:message_output_created:Sorry" || !strings.HasPrefix(evs[n-1], "finished") ||
		strings.Contains(evs[n-1], "error") {
		t.Fatalf("events = %v", evs)
	}
	if res, err := st.Result(); err != nil || !errors.Is(res.Recovered, ErrMaxTurnsExceeded) {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
}

func TestRecoveryHandlerMaxTurnsAfterResume(t *testing.T) {
	var got []RecoveryInput
	risky, err := tool.FunctionOf("risky", "d", json.RawMessage(`{"type":"object"}`), noopHandler, tool.WithNeedsApproval(tool.RequireApproval()))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	r := mustRunner(t, WithProvider(faketest.New(calls(hcall("c1", "risky")), text("never"))),
		WithMaxTurns(1), WithRecoveryHandler(handleWith("Sorry", &got)))
	_, err = r.Run(context.Background(), a, items.UserMessage("hi"))
	var paused *InterruptedError
	if !errors.As(err, &paused) {
		t.Fatalf("err = %v", err)
	}
	if err := paused.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), a, paused.State)
	if err != nil || res.FinalOutput != "Sorry" || !errors.Is(res.Recovered, ErrMaxTurnsExceeded) || len(got) != 1 {
		t.Fatalf("res = %+v, err = %v, calls = %d", res, err, len(got))
	}
}
