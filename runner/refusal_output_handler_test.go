package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/internal/outputtext"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// answerWith returns a recovery handler that answers output (or declines
// when recover is false), records its input, and counts its calls.
func answerWith(output string, recover bool, n *int, got *RecoveryInput) RecoveryHandler {
	return func(_ context.Context, in RecoveryInput) (RecoveryDecision, error) {
		*n++
		if got != nil {
			*got = in
		}
		return RecoveryDecision{Recover: recover, Output: output}, nil
	}
}

func refusal(text string) faketest.Response {
	return resp(faketest.ResponseOf(faketest.RefusalOutput("", text)))
}

func TestRecoveryHandlerConfiguration(t *testing.T) {
	fake := faketest.New()
	n := 0
	h := answerWith("x", true, &n, nil)
	for name, opts := range map[string][]Option{
		"nil":   {WithRecoveryHandler(nil)},
		"twice": {WithRecoveryHandler(h), WithRecoveryHandler(h)},
	} {
		if _, err := New(append([]Option{WithProvider(fake)}, opts...)...); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestRecoveryHandlerRefusal(t *testing.T) {
	t.Run("handled", func(t *testing.T) {
		a := mustAgent(t, "A", agent.WithModel("m"))
		n := 0
		var got RecoveryInput
		fake := faketest.New(refusal("I won't"))
		res, err := runWith(t, fake, a, "hi", WithRecoveryHandler(answerWith("Let me help differently.", true, &n, &got)))
		if err != nil || res.FinalOutput != "Let me help differently." || !errors.Is(res.Recovered, ErrModelRefusal) || n != 1 {
			t.Fatalf("res=%+v err=%v n=%d", res, err, n)
		}
		var re *RefusalError
		if !errors.As(got.Cause, &re) || re.Refusal != "I won't" || got.Execution.Agent != a.Info() || got.Execution.Depth != 0 ||
			len(got.History) != 1 || got.RejectedOutput != "" {
			t.Errorf("input %+v", got)
		}
		h := res.History()
		if len(h) != 2 || h[1].Kind != items.ItemAssistant || h[1].Text != "Let me help differently." || res.Turns != 1 || res.LastResponseID != "" {
			t.Errorf("history %+v turns %d", h, res.Turns)
		}
	})
	t.Run("declined", func(t *testing.T) {
		n := 0
		fake := faketest.New(refusal("no"))
		_, err := runWith(t, fake, mustAgent(t, "A", agent.WithModel("m")), "hi", WithRecoveryHandler(answerWith("", false, &n, nil)))
		var re *RefusalError
		if !errors.As(err, &re) || errors.Is(err, ErrRecoveryHandler) || n != 1 {
			t.Fatalf("err=%v n=%d", err, n)
		}
	})
	t.Run("handler failures", func(t *testing.T) {
		cause := errors.New("down")
		for name, h := range map[string]RecoveryHandler{
			"error": func(context.Context, RecoveryInput) (RecoveryDecision, error) { return RecoveryDecision{}, cause },
			"panic": func(context.Context, RecoveryInput) (RecoveryDecision, error) { panic("SECRET-PANIC") },
		} {
			fake := faketest.New(refusal("SECRET-REFUSAL"))
			_, err := runWith(t, fake, mustAgent(t, "A", agent.WithModel("m")), "hi", WithRecoveryHandler(h))
			var he *RecoveryHandlerError
			if !errors.As(err, &he) || !errors.Is(err, ErrRecoveryHandler) || !errors.Is(err, ErrModelRefusal) {
				t.Fatalf("%s: err = %v", name, err)
			}
			if name == "error" && !errors.Is(err, cause) {
				t.Errorf("cause lost: %v", err)
			}
			if strings.Contains(err.Error(), "SECRET") {
				t.Errorf("%s: message leaks: %v", name, err)
			}
		}
	})
	t.Run("nested refusal not handled", func(t *testing.T) {
		f := newFamily(t)
		n := 0
		fake := faketest.New(calls(call("1", "ask_c", `{"input":"q"}`)), refusal("no"), text("parent done"))
		res, err := runWith(t, fake, f.p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}),
			WithRecoveryHandler(answerWith("x", true, &n, nil)))
		if err != nil || res.FinalOutput != "parent done" || n != 0 || res.Recovered != nil {
			t.Fatalf("res=%v err=%v n=%d", res, err, n)
		}
	})
	t.Run("output guardrail on the replacement", func(t *testing.T) {
		g := outputGuard(t, "no-sorry", func(_ context.Context, in guardrail.OutputData[string]) (guardrail.Result, error) {
			return guardrail.Result{TripwireTriggered: strings.Contains(in.Output, "sorry")}, nil
		})
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputGuardrails(g))
		n := 0
		_, err := runWith(t, faketest.New(refusal("no")), a, "hi", WithRecoveryHandler(answerWith("sorry", true, &n, nil)))
		var te *guardrail.TripwireError
		if !errors.As(err, &te) || n != 1 {
			t.Fatalf("err=%v", err)
		}
	})
	t.Run("cancellation wins", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		h := func(context.Context, RecoveryInput) (RecoveryDecision, error) {
			cancel()
			return RecoveryDecision{Recover: true, Output: "late"}, nil
		}
		r := mustRunner(t, WithProvider(faketest.New(refusal("no"))), WithRecoveryHandler(h))
		if _, err := r.Run(ctx, mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("hi")); !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("session, stream, and resume", func(t *testing.T) {
		a := mustAgent(t, "A", agent.WithModel("m"))
		s := session.NewMemory()
		n := 0
		r := mustRunner(t, WithProvider(faketest.New(refusal("no"))), WithRecoveryHandler(answerWith("saved", true, &n, nil)))
		if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(s)); err != nil {
			t.Fatal(err)
		}
		h, _ := s.Load(context.Background())
		if len(h.Items) != 2 || h.Items[1].Text != "saved" {
			t.Errorf("session %+v", h.Items)
		}

		sp := faketest.NewStreaming(faketest.Stream{Response: faketest.ResponseOf(faketest.RefusalOutput("", "no"))})
		r = mustRunner(t, WithProvider(sp), WithRecoveryHandler(answerWith("streamed", true, &n, nil)))
		stream, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
		if err != nil {
			t.Fatal(err)
		}
		var last string
		for ev := range stream.Events() {
			if ie, ok := ev.(ItemEvent); ok && ie.Name == ItemEventMessageOutput {
				last = ie.Item.Text
			}
		}
		if res, err := stream.Result(); err != nil || !errors.Is(res.Recovered, ErrModelRefusal) || last != "streamed" {
			t.Fatalf("res=%v err=%v last=%q", res, err, last)
		}

		rec := &recorder{}
		ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))))
		first := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
		ie := pausedRun(t, first, ag)
		_ = ie.State.Approve("c1")
		second := mustRunner(t, WithProvider(faketest.New(refusal("no"))),
			WithRecoveryHandler(answerWith("resumed", true, &n, nil)))
		if res, err := second.Resume(context.Background(), ag, ie.State); err != nil || res.FinalOutput != "resumed" {
			t.Fatalf("resume: res=%v err=%v", res, err)
		}
	})
}

func TestRecoveryHandlerInvalidFinalOutput(t *testing.T) {
	t.Run("model answer replaced", func(t *testing.T) {
		n := 0
		var got RecoveryInput
		fake := faketest.New(text("not json"))
		res, err := runWith(t, fake, structuredAgent(t, "S"), "hi", WithRecoveryHandler(answerWith(validWeather, true, &n, &got)))
		if err != nil || n != 1 || !errors.Is(res.Recovered, output.ErrInvalidFinal) || fake.Calls() != 1 {
			t.Fatalf("res=%v err=%v n=%d", res, err, n)
		}
		if v, err := agent.FinalOutputAs[forecast](res); err != nil || v.City != "Oslo" {
			t.Errorf("value %+v %v", v, err)
		}
		var fe *output.Error
		if got.RejectedOutput != "not json" || !errors.As(got.Cause, &fe) || fe.Reason != output.ReasonInvalidJSON || len(got.History) != 1 {
			t.Errorf("input %+v", got)
		}
		if strings.Contains(got.Cause.Error(), "not json") {
			t.Errorf("message carries the rejected text: %v", got.Cause)
		}
	})
	t.Run("invalid replacement is not handled again", func(t *testing.T) {
		n := 0
		_, err := runWith(t, faketest.New(text("not json")), structuredAgent(t, "S"), "hi",
			WithRecoveryHandler(answerWith("still not json", true, &n, nil)))
		var fe *output.Error
		if !errors.As(err, &fe) || errors.Is(err, ErrRecoveryHandler) || n != 1 {
			t.Fatalf("err=%v n=%d", err, n)
		}
	})
	t.Run("declined and failing", func(t *testing.T) {
		n := 0
		_, err := runWith(t, faketest.New(text("not json")), structuredAgent(t, "S"), "hi",
			WithRecoveryHandler(answerWith("", false, &n, nil)))
		if !errors.Is(err, output.ErrInvalidFinal) || errors.Is(err, ErrRecoveryHandler) || n != 1 {
			t.Fatalf("declined: err=%v", err)
		}
		fail := func(context.Context, RecoveryInput) (RecoveryDecision, error) {
			return RecoveryDecision{}, errors.New("down")
		}
		_, err = runWith(t, faketest.New(text("not json")), structuredAgent(t, "S"), "hi", WithRecoveryHandler(fail))
		if !errors.Is(err, ErrRecoveryHandler) || !errors.Is(err, output.ErrInvalidFinal) {
			t.Fatalf("failing: err=%v", err)
		}
	})
	t.Run("tool use behavior output replaced", func(t *testing.T) {
		a := structuredAgent(t, "S", agent.WithTools(valTool(t, "t", "not weather")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
		n := 0
		var got RecoveryInput
		res, err := runWith(t, faketest.New(calls(call("1", "t", `{}`))), a, "hi",
			WithRecoveryHandler(answerWith(validWeather, true, &n, &got)))
		if err != nil || n != 1 || res.FinalOutput != validWeather || !errors.Is(res.Recovered, output.ErrInvalidFinal) {
			t.Fatalf("res=%v err=%v n=%d", res, err, n)
		}
		if got.RejectedOutput != `"not weather"` {
			t.Errorf("rejected output %q", got.RejectedOutput)
		}
	})
	t.Run("max turns output is not handled again", func(t *testing.T) {
		n := 0
		var got RecoveryInput
		_, err := runWith(t, loopingProvider(5), structuredAgent(t, "S", agent.WithTools(valTool(t, "noop", "x"))), "hi",
			WithMaxTurns(1), WithRecoveryHandler(answerWith("bad", true, &n, &got)))
		if !errors.Is(err, output.ErrInvalidFinal) || errors.Is(err, ErrRecoveryHandler) || n != 1 || !errors.Is(got.Cause, ErrMaxTurnsExceeded) {
			t.Fatalf("err=%v n=%d", err, n)
		}
	})
}

// TestRecoveryHandlerIgnoresForeignErrors: only the very error the SDK
// raised for the root execution is recoverable. One of the same type that a
// provider, a filter, or a callback returns, bare or wrapped (say, from a
// Run of its own), never reaches the handler.
func TestRecoveryHandlerIgnoresForeignErrors(t *testing.T) {
	foreign := map[string]error{
		"refusal":         &RefusalError{Refusal: "no"},
		"wrapped refusal": fmt.Errorf("inner run: %w", &RefusalError{Refusal: "no"}),
		"output error":    &output.Error{Reason: output.ReasonInvalidJSON, Err: errors.New("bad")},
		"wrapped output":  fmt.Errorf("inner run: %w", &output.Error{Reason: output.ReasonInvalidJSON, Err: errors.New("bad")}),
		"turn limit":      fmt.Errorf("inner run: %w", ErrMaxTurnsExceeded),
	}
	for name, ferr := range foreign {
		n := 0
		h := WithRecoveryHandler(answerWith("x", true, &n, nil))
		_, err := runWith(t, faketest.New(faketest.Response{Err: ferr}), structuredAgent(t, "S"), "hi", h)
		if err == nil || n != 0 {
			t.Errorf("provider %s: err=%v n=%d", name, err, n)
		}

		n = 0
		filter := WithModelInputFilter(func(context.Context, runinfo.ExecutionInfo, ModelInput) (ModelInput, error) {
			return ModelInput{}, ferr
		})
		_, err = runWith(t, faketest.New(text("never")), structuredAgent(t, "S"), "hi", h, filter)
		if err == nil || n != 0 {
			t.Errorf("filter %s: err=%v n=%d", name, err, n)
		}
	}
}

// TestRecoveredResultHoldsNoModelContent: a recovered result reports its
// cause through errors.Is and errors.As, but neither the refusal text nor
// the rejected answer survives in it, serialized or not.
func TestRecoveredResultHoldsNoModelContent(t *testing.T) {
	n := 0
	res, err := runWith(t, faketest.New(refusal("SECRET-REFUSAL")), mustAgent(t, "A", agent.WithModel("m")), "hi",
		WithRecoveryHandler(answerWith("fine", true, &n, nil)))
	if err != nil {
		t.Fatal(err)
	}
	var re *RefusalError
	if !errors.Is(res.Recovered, ErrModelRefusal) || !errors.As(res.Recovered, &re) || re.Refusal != "" {
		t.Fatalf("recovered = %#v", res.Recovered)
	}
	if b, err := json.Marshal(res); err != nil || strings.Contains(string(b), "SECRET") {
		t.Fatalf("serialized result = %s, err = %v", b, err)
	}

	var got RecoveryInput
	res, err = runWith(t, faketest.New(text("SECRET-ANSWER")), structuredAgent(t, "S"), "hi",
		WithRecoveryHandler(answerWith(validWeather, true, &n, &got)))
	if err != nil {
		t.Fatal(err)
	}
	var fe *output.Error
	if !errors.Is(res.Recovered, output.ErrInvalidFinal) || !errors.As(res.Recovered, &fe) ||
		fe.Reason != output.ReasonInvalidJSON || fe.AgentID == "" || outputtext.Text(fe) != "" {
		t.Fatalf("recovered = %#v", res.Recovered)
	}
	if got.RejectedOutput != "SECRET-ANSWER" {
		t.Fatalf("handler input = %+v", got)
	}
	if b, err := json.Marshal(res); err != nil || strings.Contains(string(b), "SECRET") {
		t.Fatalf("serialized result = %s, err = %v", b, err)
	}
}
