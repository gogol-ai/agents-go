package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
)

// TestContractHookInfoIsOwnedByTheCallback: every callback gets its own copy
// of requests, responses, calls, and results, objects behind pointers
// included. A callback that scribbles over its copy, or keeps it and changes
// it after the Run, affects neither the Run, nor the next callback, nor the
// provider.
func TestContractHookInfoIsOwnedByTheCallback(t *testing.T) {
	rec := &recorder{}
	fn := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fn))
	var kept struct {
		sync.Mutex
		start []hooks.LLMStartInfo
		end   []hooks.LLMEndInfo
		tools []hooks.ToolEndInfo
	}
	scribbling := hooks.Hooks{
		OnLLMStart: func(_ context.Context, in hooks.LLMStartInfo) error {
			kept.Lock()
			kept.start = append(kept.start, in)
			kept.Unlock()
			for i := range in.Request.Items {
				in.Request.Items[i].Text = "scribble"
				if c := in.Request.Items[i].ToolCall; c != nil {
					c.Arguments[0] = 'X'
				}
				if r := in.Request.Items[i].ToolResult; r != nil {
					r.Output = "scribble"
				}
			}
			for i := range in.Request.Tools {
				in.Request.Tools[i].Parameters[0] = 'X'
			}
			return nil
		},
		OnLLMEnd: func(_ context.Context, in hooks.LLMEndInfo) error {
			kept.Lock()
			kept.end = append(kept.end, in)
			kept.Unlock()
			for i := range in.Response.Output {
				if o := in.Response.Output[i]; o.ToolCall != nil {
					o.ToolCall.Arguments[0] = 'X'
					o.ToolCall.Name = "scribble"
				}
				if o := in.Response.Output[i]; o.Text != nil {
					*o.Text = "scribble"
				}
			}
			if in.Response.Usage != nil {
				in.Response.Usage.InputTokens = 999
			}
			return nil
		},
		OnToolStart: func(_ context.Context, in hooks.ToolStartInfo) error {
			in.Call.Arguments[0] = 'X'
			return nil
		},
		OnToolEnd: func(_ context.Context, in hooks.ToolEndInfo) error {
			kept.Lock()
			kept.tools = append(kept.tools, in)
			kept.Unlock()
			in.Result.Output = "scribble"
			in.Call.Arguments[0] = 'X'
			return nil
		},
	}
	// The second callback checks that it saw pristine values.
	var seen []string
	checking := hooks.Hooks{
		OnLLMStart: func(_ context.Context, in hooks.LLMStartInfo) error {
			for _, it := range in.Request.Items {
				if it.Text == "scribble" || (it.ToolCall != nil && it.ToolCall.Arguments[0] == 'X') {
					seen = append(seen, "llm start saw a scribble")
				}
			}
			for _, d := range in.Request.Tools {
				if d.Parameters[0] == 'X' {
					seen = append(seen, "tool definition saw a scribble")
				}
			}
			return nil
		},
		OnLLMEnd: func(_ context.Context, in hooks.LLMEndInfo) error {
			for _, o := range in.Response.Output {
				if (o.ToolCall != nil && (o.ToolCall.Name != "safe" || o.ToolCall.Arguments[0] != '{')) ||
					(o.Text != nil && *o.Text == "scribble") {
					seen = append(seen, "llm end saw a scribble")
				}
			}
			if in.Response.Usage != nil && in.Response.Usage.InputTokens == 999 {
				seen = append(seen, "usage saw a scribble")
			}
			return nil
		},
		OnToolStart: func(_ context.Context, in hooks.ToolStartInfo) error {
			if in.Call.Arguments[0] != '{' {
				seen = append(seen, "tool start saw a scribble")
			}
			return nil
		},
		OnToolEnd: func(_ context.Context, in hooks.ToolEndInfo) error {
			if in.Result.Output == "scribble" || in.Call.Arguments[0] != '{' {
				seen = append(seen, "tool end saw a scribble")
			}
			return nil
		},
	}
	usageResp := withUsage(faketest.Response{Response: callsResp(fc("c1", "safe", `{"n":1}`))}, 3, 4)
	var requests []model.Request
	provider := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		requests = append(requests, faketest.CloneRequest(req))
		if len(requests) == 1 {
			return usageResp.Response, nil
		}
		return faketest.TextResponse("final"), nil
	})
	r := mustRunner(t, WithProvider(provider), WithRunHooks(scribbling, checking))
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	if len(seen) != 0 {
		t.Errorf("a callback saw another callback's changes: %v", seen)
	}
	// What the provider got, and the history, are untouched.
	if requests[0].Items[0].Text != "go" || string(requests[0].Tools[0].Parameters[:1]) != "{" {
		t.Errorf("the provider saw a callback's change: %+v", requests[0])
	}
	if got := requests[1].Items[1].ToolCall; got.Name != "safe" || string(got.Arguments) != `{"n":1}` {
		t.Errorf("history call = %+v", got)
	}
	if got := rec.get(); len(got) != 1 || got[0] != "safe:1" {
		t.Errorf("the handler saw changed arguments: %v", got)
	}
	if res.FinalOutput != "final" || res.Usage.InputTokens != 3 {
		t.Errorf("result = %q, usage %+v", res.FinalOutput, res.Usage)
	}
	// Info kept after the Run is still the callback's own to change.
	for _, in := range kept.start {
		in.Request.Items[0].Text = "after"
	}
	for _, in := range kept.tools {
		in.Result.Output = "after"
	}
	if h := res.History(); h[0].Text != "go" || h[2].ToolResult.Output == "after" || h[2].ToolResult.Output == "scribble" {
		t.Errorf("history changed through kept Info: %q, %q", h[0].Text, h[2].ToolResult.Output)
	}
}

// TestContractHooksZeroAndSharedAcrossConcurrentRuns: the zero Hooks observes
// nothing, a registered callback shared by concurrent Runs is called by all
// of them, and the Run's own state needs no locking from the callback.
func TestContractHooksZeroAndSharedAcrossConcurrentRuns(t *testing.T) {
	var starts, ends atomic.Int64
	h := hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { starts.Add(1); return nil },
		OnAgentEnd:   func(context.Context, hooks.AgentEndInfo) error { ends.Add(1); return nil },
	}
	provider := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(provider), WithRunHooks(hooks.Hooks{}, h, hooks.Hooks{}))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithHooks(h))
	var wg sync.WaitGroup
	for range 12 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 5 {
				if _, err := r.Run(context.Background(), ag, items.UserMessage("go"), AddRunHooks(h)); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	// Per Run: the Runner's, the Run's, and the Agent's hook fire.
	if starts.Load() != 12*5*3 || ends.Load() != 12*5*3 {
		t.Errorf("starts = %d, ends = %d", starts.Load(), ends.Load())
	}
}

// TestContractHookContextCancellation: a callback that cancels the Run's
// context fails the Run with the context's error, not with a *hooks.Error, and
// a callback's error is a *hooks.Error that matches hooks.ErrFailed and its cause
// through wrapping.
func TestContractHookContextCancellation(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	provider := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	ctx, cancel := context.WithCancel(context.Background())
	r := mustRunner(t, WithProvider(provider), WithRunHooks(hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { cancel(); return io.ErrUnexpectedEOF },
	}))
	_, err := r.Run(ctx, ag, items.UserMessage("go"))
	var he *hooks.Error
	if !errors.Is(err, context.Canceled) || errors.As(err, &he) {
		t.Errorf("cancelled hook: %v", err)
	}
	if provider.Calls() != 0 {
		t.Errorf("provider called after cancellation")
	}
	r = mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})), WithRunHooks(hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { return io.ErrUnexpectedEOF },
	}))
	_, err = r.Run(context.Background(), ag, items.UserMessage("go"))
	wrapped := fmt.Errorf("app: %w", err)
	if !errors.As(wrapped, &he) || he.Hook != hooks.AgentStart || !errors.Is(wrapped, hooks.ErrFailed) || !errors.Is(wrapped, io.ErrUnexpectedEOF) {
		t.Errorf("hook error: %v", wrapped)
	}
}

// TestContractHandlerArgumentsAreCopies: what a recovery handler, a model
// input filter, and a session input filter receive is theirs to change.
func TestContractHandlerArgumentsAreCopies(t *testing.T) {
	t.Run("refusal handler", func(t *testing.T) {
		ag := mustAgent(t, "a", agent.WithModel("m"))
		provider := faketest.New(faketest.Response{Response: faketest.ResponseOf(faketest.RefusalOutput("", "no way"))})
		r := mustRunner(t, WithProvider(provider), WithRecoveryHandler(func(_ context.Context, in RecoveryInput) (RecoveryDecision, error) {
			in.History[0].Text = "scribble"
			in.Cause.(*RefusalError).Refusal = "scribble"
			return RecoveryDecision{}, nil // decline: the Run fails with its own error
		}))
		_, err := r.Run(context.Background(), ag, items.UserMessage("go"))
		var re *RefusalError
		if !errors.Is(err, ErrModelRefusal) || !errors.As(err, &re) || re.Refusal != "no way" {
			t.Errorf("err = %v, refusal %+v", err, re)
		}
	})
	t.Run("invalid final output handler", func(t *testing.T) {
		ot, err := output.TypeOf[map[string]any](json.RawMessage(`{"type":"object"}`))
		if err != nil {
			t.Fatal(err)
		}
		ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot))
		provider := faketest.New(faketest.Response{Response: faketest.TextResponse("not json")})
		var in0 RecoveryInput
		r := mustRunner(t, WithProvider(provider), WithRecoveryHandler(func(_ context.Context, in RecoveryInput) (RecoveryDecision, error) {
			in0 = in
			in.History[0].Text = "scribble"
			fe := in.Cause.(*output.Error)
			fe.Reason = output.Reason(99)
			fe.Err = errors.New("scribble")
			return RecoveryDecision{}, nil
		}))
		_, err = r.Run(context.Background(), ag, items.UserMessage("go"))
		var fe *output.Error
		if !errors.Is(err, output.ErrInvalidFinal) || !errors.As(err, &fe) || fe.Reason != output.ReasonInvalidJSON || fe.Err == nil || fe.Err.Error() == "scribble" {
			t.Errorf("err = %v, %+v", err, fe)
		}
		if in0.RejectedOutput != "not json" {
			t.Errorf("handler output = %q", in0.RejectedOutput)
		}
	})
	t.Run("model input filter", func(t *testing.T) {
		ag := mustAgent(t, "a", agent.WithModel("m"))
		var kept []items.Item
		var requests []model.Request
		provider := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
			requests = append(requests, faketest.CloneRequest(req))
			return faketest.TextResponse("ok"), nil
		})
		r := mustRunner(t, WithProvider(provider),
			WithModelInputFilter(func(_ context.Context, _ runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
				in.Items[0].Text = "scribble" // the filter's own copy
				out := []items.Item{{Kind: items.ItemUser, Text: "filtered"}}
				kept = out
				return ModelInput{Instructions: in.Instructions, Items: out}, nil
			}),
			// Runs after the filter and before the provider: a retained
			// filter result changes here, after the Runner has copied it.
			WithRunHooks(hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { kept[0].Text = "late"; return nil }}))
		res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
		if err != nil {
			t.Fatal(err)
		}
		if requests[0].Items[0].Text != "filtered" {
			t.Errorf("the request carried a late change: %q", requests[0].Items[0].Text)
		}
		if h := res.History(); h[0].Text != "go" {
			t.Errorf("history = %q", h[0].Text)
		}
	})
	t.Run("session input filter", func(t *testing.T) {
		mem := session.NewMemory()
		h, _ := mem.Load(context.Background())
		old := []items.Item{
			{Kind: items.ItemUser, Text: "old"},
			{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "o1", Name: "t", Arguments: []byte(`{"a":1}`)}},
			{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "o1", Output: "o"}},
		}
		if _, err := mem.Append(context.Background(), h.Version, old); err != nil {
			t.Fatal(err)
		}
		ag := mustAgent(t, "a", agent.WithModel("m"))
		provider := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
		var kept []items.Item
		r := mustRunner(t, WithProvider(provider), WithSessionInputFilter(func(_ context.Context, in SessionInputData) ([]items.Item, error) {
			in.History[0].Text = "scribble"
			in.History[1].ToolCall.Arguments[0] = 'X'
			in.Input.Text = "scribble"
			kept = in.History
			return in.History, nil
		}), WithRunHooks(hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error {
			kept[0].Text = "late" // the filter result was copied when it returned
			return nil
		}}))
		res, err := r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(mem))
		if err != nil {
			t.Fatal(err)
		}
		stored, _ := mem.Load(context.Background())
		if stored.Items[0].Text != "old" || string(stored.Items[1].ToolCall.Arguments) != `{"a":1}` || stored.Items[3].Text != "go" {
			t.Errorf("the Session was changed through the filter's argument: %+v", stored.Items)
		}
		if h := res.History(); h[0].Text != "scribble" || h[len(h)-2].Text != "go" {
			// The filter's result (changed before it returned) is what the Run started from.
			t.Errorf("history = %v", kinds(h))
		}
	})
}

// TestContractHandlerCallsAreConcurrentAcrossRuns: handlers and filters shared
// by a Runner are called by concurrent Runs, each on its own goroutine, with
// its own arguments.
func TestContractHandlerCallsAreConcurrentAcrossRuns(t *testing.T) {
	var filterCalls, sessionCalls atomic.Int64
	provider := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(provider),
		WithModelInputFilter(func(_ context.Context, _ runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
			filterCalls.Add(1)
			in.Items[0].Text += "!"
			return in, nil
		}),
		WithSessionInputFilter(func(_ context.Context, in SessionInputData) ([]items.Item, error) {
			sessionCalls.Add(1)
			return in.History, nil
		}))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	var wg sync.WaitGroup
	for w := range 10 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sess := session.NewMemory() // one conversation per goroutine
			for i := range 4 {
				if _, err := r.Run(context.Background(), ag, items.UserMessage(fmt.Sprint(w, i)), WithSession(sess)); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	if filterCalls.Load() != 40 || sessionCalls.Load() != 40 {
		t.Errorf("filter calls = %d, session filter calls = %d", filterCalls.Load(), sessionCalls.Load())
	}
}

// TestContractErrorMatching: every error type matches its sentinel and its
// cause with errors.Is, and is found by errors.As, also through the wrapping
// an application adds with fmt.Errorf and errors.Join.
func TestContractErrorMatching(t *testing.T) {
	cause := errors.New("cause")
	cases := []struct {
		name     string
		err      error
		sentinel error
		extra    []error // further targets that must match
		not      []error // targets that must not match
		as       func(error) bool
	}{
		{"hooks.Error", &hooks.Error{Hook: hooks.ToolEnd, Err: cause}, hooks.ErrFailed, []error{cause}, []error{guardrail.ErrFailed},
			func(e error) bool { var t *hooks.Error; return errors.As(e, &t) && t.Hook == hooks.ToolEnd }},
		{"guardrail.Error", &guardrail.Error{Kind: guardrail.KindInput, Err: cause}, guardrail.ErrFailed, []error{cause},
			[]error{guardrail.ErrTripwire, guardrail.ErrInputTripwire},
			func(e error) bool { var t *guardrail.Error; return errors.As(e, &t) && t.Kind == guardrail.KindInput }},
		{"guardrail.TripwireError input", &guardrail.TripwireError{Kind: guardrail.KindInput}, guardrail.ErrTripwire, []error{guardrail.ErrInputTripwire},
			[]error{guardrail.ErrOutputTripwire, guardrail.ErrToolInputTripwire, guardrail.ErrToolOutputTripwire, guardrail.ErrFailed},
			func(e error) bool { var t *guardrail.TripwireError; return errors.As(e, &t) }},
		{"guardrail.TripwireError tool output", &guardrail.TripwireError{Kind: guardrail.KindToolOutput}, guardrail.ErrTripwire, []error{guardrail.ErrToolOutputTripwire},
			[]error{guardrail.ErrInputTripwire, guardrail.ErrOutputTripwire}, nil},
		{"SessionCommitError", &SessionCommitError{Err: session.ErrConflict}, ErrSessionCommit, []error{session.ErrConflict}, []error{ErrSessionLoad},
			func(e error) bool { var t *SessionCommitError; return errors.As(e, &t) }},
		{"SessionInputFilterError", &SessionInputFilterError{Err: cause}, ErrSessionInputFilter, []error{cause}, []error{session.ErrInvalidHistory},
			func(e error) bool { var t *SessionInputFilterError; return errors.As(e, &t) }},
		{"ModelInputFilterError", &ModelInputFilterError{Err: cause}, ErrModelInputFilter, []error{cause}, nil,
			func(e error) bool { var t *ModelInputFilterError; return errors.As(e, &t) }},
		{"output.Error", &output.Error{Reason: output.ReasonSchemaViolation, Err: cause}, output.ErrInvalidFinal,
			[]error{model.ErrInvalidResponse, cause}, nil,
			func(e error) bool {
				var t *output.Error
				return errors.As(e, &t) && t.Reason == output.ReasonSchemaViolation
			}},
		{"RefusalError", &RefusalError{Refusal: "no"}, ErrModelRefusal, nil, []error{output.ErrInvalidFinal},
			func(e error) bool { var t *RefusalError; return errors.As(e, &t) && t.Refusal == "no" }},
		{"RecoveryHandlerError", &RecoveryHandlerError{Err: cause, Cause: ErrMaxTurnsExceeded}, ErrRecoveryHandler,
			[]error{cause, ErrMaxTurnsExceeded}, []error{ErrTotalTurnsExceeded},
			func(e error) bool { var t *RecoveryHandlerError; return errors.As(e, &t) }},
		{"ToolUseBehaviorError", &agent.ToolUseBehaviorError{Err: cause}, agent.ErrToolUseBehavior, []error{cause}, nil,
			func(e error) bool { var t *agent.ToolUseBehaviorError; return errors.As(e, &t) }},
		{"InstructionsError", &agent.InstructionsError{Err: cause}, agent.ErrInstructionsFailed, []error{cause}, nil,
			func(e error) bool { var t *agent.InstructionsError; return errors.As(e, &t) }},
		{"IsEnabledError", &IsEnabledError{Err: cause}, ErrIsEnabledFailed, []error{cause}, nil,
			func(e error) bool { var t *IsEnabledError; return errors.As(e, &t) }},
		{"HandoffError", &agent.HandoffError{Stage: agent.HandoffStageInputFilter, Err: cause}, agent.ErrHandoffFailed, []error{cause}, nil,
			func(e error) bool {
				var t *agent.HandoffError
				return errors.As(e, &t) && t.Stage == agent.HandoffStageInputFilter
			}},
		{"AgentToolOutputError", &agent.AgentToolOutputError{Err: cause}, agent.ErrAgentToolOutputFailed, []error{cause}, []error{ErrAgentToolFailed},
			func(e error) bool { var t *agent.AgentToolOutputError; return errors.As(e, &t) }},
		{"InterruptedError", &InterruptedError{}, ErrInterrupted, nil, []error{ErrInvalidRunState},
			func(e error) bool { var t *InterruptedError; return errors.As(e, &t) }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			wrappers := map[string]error{
				"bare":    c.err,
				"wrapped": fmt.Errorf("app: %w", c.err),
				"joined":  errors.Join(errors.New("x"), fmt.Errorf("mid: %w", c.err)),
				"twice":   fmt.Errorf("outer: %w", fmt.Errorf("inner: %w", c.err)),
			}
			for how, e := range wrappers {
				if !errors.Is(e, c.sentinel) {
					t.Errorf("%s: does not match %v", how, c.sentinel)
				}
				for _, x := range c.extra {
					if !errors.Is(e, x) {
						t.Errorf("%s: does not match %v", how, x)
					}
				}
				for _, x := range c.not {
					if errors.Is(e, x) {
						t.Errorf("%s: matches %v", how, x)
					}
				}
				if c.as != nil && !c.as(e) {
					t.Errorf("%s: errors.As failed", how)
				}
				if e.Error() == "" {
					t.Errorf("%s: empty message", how)
				}
			}
		})
	}
}

// TestContractErrorTypesZeroValuesDoNotPanic: the zero value of each error
// type is a valid error value (only a nil pointer is not).
func TestContractErrorTypesZeroValuesDoNotPanic(t *testing.T) {
	for _, e := range []error{
		&hooks.Error{}, &guardrail.Error{}, &guardrail.TripwireError{}, &SessionCommitError{}, &SessionInputFilterError{},
		&ModelInputFilterError{}, &output.Error{}, &RefusalError{}, &RecoveryHandlerError{}, &agent.ToolUseBehaviorError{},
		&agent.InstructionsError{}, &IsEnabledError{}, &agent.HandoffError{}, &agent.AgentToolOutputError{}, &InterruptedError{},
	} {
		if e.Error() == "" {
			t.Errorf("%T: empty message", e)
		}
		_ = errors.Is(e, hooks.ErrFailed)
	}
}

// TestContractSessionCommitErrorOwnership: Items of a commit error belong to
// the caller; Result is the Run's own result.
func TestContractSessionCommitErrorOwnership(t *testing.T) {
	sess := &failingAppend{Memory: session.NewMemory()}
	ag := mustAgent(t, "a", agent.WithModel("m"))
	provider := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	res, err := mustRunner(t, WithProvider(provider)).Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
	var ce *SessionCommitError
	if res != nil || !errors.As(err, &ce) || !errors.Is(err, ErrSessionCommit) || !errors.Is(err, session.ErrConflict) {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if len(ce.Items) != 2 || ce.Result == nil || ce.Result.FinalOutput != "ok" {
		t.Fatalf("commit error = %+v", ce)
	}
	ce.Items[0].Text = "scribble"
	if h := ce.Result.History(); h[0].Text != "go" {
		t.Errorf("Items share memory with the result's history")
	}
	if u, ok := UsageFromError(err); !ok || u != ce.Result.Usage {
		t.Errorf("usage = %+v, %v", u, ok)
	}
}

type failingAppend struct{ *session.Memory }

func (f *failingAppend) Append(context.Context, session.Version, []items.Item) (session.Version, error) {
	return 0, session.ErrConflict
}
