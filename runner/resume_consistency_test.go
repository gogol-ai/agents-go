package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// pausedVia pauses ag on the scripted responses, Session-backed when
// withSession, approves every pending call, and returns the state after a
// serialization round trip, with its Session (nil without one).
func pausedVia(t *testing.T, ag *agent.Agent, withSession bool, responses []model.Response, opts ...Option) (*RunState, session.Session) {
	t.Helper()
	script := make([]faketest.Response, len(responses))
	for i, r := range responses {
		script[i] = faketest.Response{Response: r}
	}
	r := mustRunner(t, append([]Option{WithProvider(faketest.New(script...))}, opts...)...)
	var sess session.Session
	var err error
	if withSession {
		cs := &callCountingSession{Memory: session.NewMemory()}
		sess = cs
		_, err = r.Run(context.Background(), ag, items.UserMessage("go"), WithSession(sess))
		// Count only what the resume does.
		cs.loads, cs.appends = 0, 0
	} else {
		_, err = r.Run(context.Background(), ag, items.UserMessage("go"))
	}
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("Run: %v; want an interruption", err)
	}
	for _, p := range ie.State.Pending() {
		if err := ie.State.Approve(p.CallID); err != nil {
			t.Fatal(err)
		}
	}
	return loadState(t, mustJSON(t, ie.State)), sess
}

// callCountingSession counts the Load and Append calls of a Session.
type callCountingSession struct {
	*session.Memory
	loads, appends int
}

func (c *callCountingSession) Load(ctx context.Context) (session.History, error) {
	c.loads++
	return c.Memory.Load(ctx)
}

func (c *callCountingSession) Append(ctx context.Context, expected session.Version, list []items.Item) (session.Version, error) {
	c.appends++
	return c.Memory.Append(ctx, expected, list)
}

// resumeVia is one resume entry point, ranging over a stream to its end.
type resumeVia struct {
	session bool
	resume  func(ctx context.Context, r *Runner, sess session.Session, ag *agent.Agent, st *RunState, opts ...RunOption) error
}

func resumeVias() map[string]resumeVia {
	drain := func(s *RunStream, err error) error {
		if err != nil {
			return err
		}
		for range s.Events() {
		}
		_, err = s.Result()
		return err
	}
	return map[string]resumeVia{
		"Resume": {resume: func(ctx context.Context, r *Runner, _ session.Session, ag *agent.Agent, st *RunState, opts ...RunOption) error {
			_, err := r.Resume(ctx, ag, st, opts...)
			return err
		}},
		"ResumeStreamed": {resume: func(ctx context.Context, r *Runner, _ session.Session, ag *agent.Agent, st *RunState, opts ...RunOption) error {
			return drain(r.ResumeStreamed(ctx, ag, st, opts...))
		}},
		"ResumeWithSession": {session: true, resume: func(ctx context.Context, r *Runner, sess session.Session, ag *agent.Agent, st *RunState, opts ...RunOption) error {
			_, err := r.Resume(ctx, ag, st, append([]RunOption{WithSession(sess)}, opts...)...)
			return err
		}},
		"ResumeStreamedWithSession": {session: true, resume: func(ctx context.Context, r *Runner, sess session.Session, ag *agent.Agent, st *RunState, opts ...RunOption) error {
			return drain(r.ResumeStreamed(ctx, ag, st, append([]RunOption{WithSession(sess)}, opts...)...))
		}},
	}
}

// riskyFreeAgent has "risky", which needs approval, and "free", which does
// not, both logging to rec.
func riskyFreeAgent(t *testing.T, rec *recorder, freeOpts ...tool.Option) *agent.Agent {
	t.Helper()
	return mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(
		logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval())),
		logTool(t, rec, "free", freeOpts...)))
}

// wantRefused checks a refused resume: err matches want, nothing ran, the
// claim function was not called, no model was asked, the Session was
// neither loaded nor written, and the state can be resumed again.
func wantRefused(t *testing.T, err, want error, st *RunState, rec *recorder, store *claimStore, fake *faketest.Provider, sess session.Session) {
	t.Helper()
	if !errors.Is(err, want) {
		t.Fatalf("err = %v, want %v", err, want)
	}
	if st.consumed {
		t.Error("the state was consumed")
	}
	if ran := rec.get(); len(ran) != 0 {
		t.Errorf("ran %v", ran)
	}
	if store.count() != 0 {
		t.Errorf("claims = %d, want 0", store.count())
	}
	if n := len(fake.Requests()); n != 0 {
		t.Errorf("model requests = %d, want 0", n)
	}
	if cs, ok := sess.(*callCountingSession); ok && (cs.loads != 0 || cs.appends != 0) {
		t.Errorf("session loads = %d, appends = %d; want none", cs.loads, cs.appends)
	}
	wantSessionUntouched(t, sess)
}

func TestResumeRefusesReservedToolCallsOverTheLimit(t *testing.T) {
	batch := callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "free", `{"n":2}`), fc("c3", "free", `{"n":3}`))
	for name, via := range resumeVias() {
		t.Run(name, func(t *testing.T) {
			rec := &recorder{}
			ag := riskyFreeAgent(t, rec)
			st, sess := pausedVia(t, ag, via.session, []model.Response{batch}, WithMaxToolCalls(4))
			if st.cp.ToolCalls != 3 {
				t.Fatalf("reserved = %d, want 3", st.cp.ToolCalls)
			}

			store := &claimStore{}
			fake := faketest.New(text("done"))
			small := mustRunner(t, WithProvider(fake), WithMaxToolCalls(2), WithResumeClaim(store.claim))
			err := via.resume(context.Background(), small, sess, ag, st)
			wantRefused(t, err, ErrToolCallBudgetExceeded, st, rec, store, fake, sess)

			// The limit equal to the reserved calls runs the batch: it is
			// not charged again, or it would not fit.
			exact := mustRunner(t, WithProvider(faketest.New(text("done"))), WithMaxToolCalls(3), WithResumeClaim(store.claim))
			if err := via.resume(context.Background(), exact, sess, ag, st); err != nil {
				t.Fatal(err)
			}
			if got, want := rec.get(), []string{"risky:1", "free:2", "free:3"}; !slices.Equal(got, want) {
				t.Errorf("ran %v, want %v", got, want)
			}
			if !st.consumed || store.count() != 1 {
				t.Errorf("consumed = %v, claims = %d", st.consumed, store.count())
			}
		})
	}
}

func TestResumeToolCallLimitFromATurnOverride(t *testing.T) {
	// 4 calls in the first turn and 16 in the second: 20 reserved, above
	// the 16 the default tool-call limit gives one turn.
	first := make([]items.FunctionCall, 4)
	for i := range first {
		first[i] = fc(fmt.Sprintf("a%d", i), "free", `{"n":1}`)
	}
	second := []items.FunctionCall{fc("c1", "risky", `{"n":1}`)}
	for i := 1; i < maxToolCallsPerResponse; i++ {
		second = append(second, fc(fmt.Sprintf("b%d", i), "free", `{"n":2}`))
	}
	for name, via := range resumeVias() {
		t.Run(name, func(t *testing.T) {
			rec := &recorder{}
			ag := riskyFreeAgent(t, rec)
			st, sess := pausedVia(t, ag, via.session, []model.Response{callsResp(first...), callsResp(second...)})
			if st.cp.ToolCalls != 20 {
				t.Fatalf("reserved = %d, want 20", st.cp.ToolCalls)
			}
			rec.log = nil

			store := &claimStore{}
			fake := faketest.New(text("done"))
			r := mustRunner(t, WithProvider(fake), WithResumeClaim(store.claim))
			err := via.resume(context.Background(), r, sess, ag, st, OverrideMaxTurns(1))
			if want := defaultMaxToolCalls(1); want != 16 {
				t.Fatalf("default tool calls for one turn = %d", want)
			}
			wantRefused(t, err, ErrToolCallBudgetExceeded, st, rec, store, fake, sess)
		})
	}
}

// agentToolNamed is an AgentTool called name, with approval when
// needsApproval, whose nested Agent asks the model.
func agentToolNamed(t *testing.T, name string, needsApproval bool) *agent.AgentTool {
	t.Helper()
	opts := []agent.AgentToolOption{agent.WithAgentToolName(name)}
	if needsApproval {
		opts = append(opts, agent.WithAgentToolNeedsApproval(tool.RequireApproval()))
	}
	return mustAgentTool(t, mustAgent(t, "sub", agent.WithModel("m")), opts...)
}

// inputTool is a function tool called name taking the AgentTool argument
// shape {"input": ...}, logging to rec.
func inputTool(t *testing.T, rec *recorder, name string, opts ...tool.Option) *tool.Function {
	t.Helper()
	f, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object","properties":{"input":{"type":"string"}}}`),
		func(_ context.Context, in struct {
			Input string `json:"input"`
		}) (string, error) {
			rec.add(name + ":" + in.Input)
			return "done", nil
		}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestResumeRefusesAChangedToolKind(t *testing.T) {
	approval := tool.WithNeedsApproval(tool.RequireApproval())
	cases := []struct {
		name string
		// paused and resumed build the Agent the Run pauses with and the
		// Agent it is resumed with; both log to rec.
		paused, resumed func(t *testing.T, rec *recorder) *agent.Agent
		batch           model.Response
	}{
		{
			name: "function tool became an AgentTool",
			paused: func(t *testing.T, rec *recorder) *agent.Agent {
				return mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(inputTool(t, rec, "op", approval)))
			},
			resumed: func(t *testing.T, rec *recorder) *agent.Agent {
				return mustAgent(t, "a", agent.WithModel("m"), agent.WithAgentTools(agentToolNamed(t, "op", true)))
			},
			batch: callsResp(fc("c1", "op", `{"input":"x"}`)),
		},
		{
			name: "AgentTool became a function tool",
			paused: func(t *testing.T, rec *recorder) *agent.Agent {
				return mustAgent(t, "a", agent.WithModel("m"), agent.WithAgentTools(agentToolNamed(t, "op", true)))
			},
			resumed: func(t *testing.T, rec *recorder) *agent.Agent {
				return mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(inputTool(t, rec, "op", approval)))
			},
			batch: callsResp(fc("c1", "op", `{"input":"x"}`)),
		},
		{
			name: "call that needed no approval",
			paused: func(t *testing.T, rec *recorder) *agent.Agent {
				return mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(
					logTool(t, rec, "risky", approval), inputTool(t, rec, "op")))
			},
			resumed: func(t *testing.T, rec *recorder) *agent.Agent {
				return mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "risky", approval)),
					agent.WithAgentTools(agentToolNamed(t, "op", false)))
			},
			batch: callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "op", `{"input":"x"}`)),
		},
	}
	for _, tc := range cases {
		for name, via := range resumeVias() {
			t.Run(tc.name+"/"+name, func(t *testing.T) {
				rec := &recorder{}
				st, sess := pausedVia(t, tc.paused(t, rec), via.session, []model.Response{tc.batch})

				store := &claimStore{}
				fake := faketest.New(text("done"))
				r := mustRunner(t, WithProvider(fake), WithResumeClaim(store.claim))
				err := via.resume(context.Background(), r, sess, tc.resumed(t, rec), st)
				wantRefused(t, err, ErrInvalidRunState, st, rec, store, fake, sess)

				// The same state resumes with the Agent it paused with.
				// An AgentTool's nested Agent answers first.
				ok := mustRunner(t, WithProvider(faketest.New(text("nested"), text("done"))), WithResumeClaim(store.claim))
				if err := via.resume(context.Background(), ok, sess, tc.paused(t, rec), st); err != nil {
					t.Fatal(err)
				}
				if !st.consumed || store.count() != 1 {
					t.Errorf("consumed = %v, claims = %d", st.consumed, store.count())
				}
			})
		}
	}
}

func TestResumeKeepsTheKindOfACallRejectedForItsArguments(t *testing.T) {
	approval := tool.WithNeedsApproval(tool.RequireApproval())
	batch := callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "op", `{"input":7}`))
	for name, via := range resumeVias() {
		t.Run(name, func(t *testing.T) {
			rec := &recorder{}
			paused := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "risky", approval), inputTool(t, rec, "op")))
			st, sess := pausedVia(t, paused, via.session, []model.Response{batch}, WithToolErrorPolicy(ToolErrorPolicy{Arguments: ReturnErrorToModel}))
			if st.pending.calls[1].status != callRejected {
				t.Fatal("c2 was not rejected for its arguments")
			}

			var types []tool.Type
			keepTypes := agent.ToolsToFinalOutput(func(_ context.Context, in agent.ToolResultsInput) (agent.ToolUseDecision, error) {
				for _, res := range in.Results {
					types = append(types, res.ToolType)
				}
				return agent.ToolUseDecision{}, nil
			})
			resumed := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "risky", approval)),
				agent.WithAgentTools(agentToolNamed(t, "op", false)), agent.WithToolUseBehavior(keepTypes))
			fake := faketest.New(text("done"))
			r := mustRunner(t, WithProvider(fake), WithToolErrorPolicy(ToolErrorPolicy{Arguments: ReturnErrorToModel}))
			if err := via.resume(context.Background(), r, sess, resumed, st); err != nil {
				t.Fatal(err)
			}
			if got := rec.get(); !slices.Equal(got, []string{"risky:1"}) {
				t.Errorf("ran %v", got)
			}
			// Only the root's final model call: the nested Agent never ran.
			if n := len(fake.Requests()); n != 1 {
				t.Errorf("model requests = %d, want 1", n)
			}
			if !slices.Equal(types, []tool.Type{tool.TypeFunction, tool.TypeFunction}) {
				t.Errorf("result types = %v", types)
			}
		})
	}
}

func TestResumeDoesNotEvaluateAddedPolicies(t *testing.T) {
	rec := &recorder{}
	st, _ := pausedVia(t, riskyFreeAgent(t, rec), false,
		[]model.Response{callsResp(fc("c1", "risky", `{"n":1}`), fc("c2", "free", `{"n":2}`))})
	resumed := riskyFreeAgent(t, rec, tool.WithNeedsApproval(tool.RequireApproval()))
	r := mustRunner(t, WithProvider(faketest.New(text("done"))))
	if _, err := r.Resume(context.Background(), resumed, st); err != nil {
		t.Fatalf("Resume: %v; want the batch to run without a new pause", err)
	}
	if got, want := rec.get(), []string{"risky:1", "free:2"}; !slices.Equal(got, want) {
		t.Errorf("ran %v, want %v", got, want)
	}
}
