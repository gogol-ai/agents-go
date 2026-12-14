package runner

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

var returnArguments = WithToolErrorPolicy(ToolErrorPolicy{Arguments: ReturnErrorToModel})

func TestInvalidArgumentsDefaultFails(t *testing.T) {
	rec := &recorder{}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "t")))
	fake := faketest.New(calls(call("1", "t", `{"n":1}`), call("2", "t", `{"n":"x"}`)), text("done"))
	_, err := runWith(t, fake, a, "hi")
	var ae *tool.ArgumentsError
	if !errors.As(err, &ae) || len(rec.get()) != 0 {
		t.Fatalf("err=%v ran=%v", err, rec.get())
	}
}

func TestInvalidArgumentsAnsweredWithError(t *testing.T) {
	rec := &recorder{}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "t")))
	fake := faketest.New(
		calls(call("1", "t", `{"n":"s3cret"}`), call("2", "t", `{"n":2}`), call("3", "t", `["s3cret"]`)),
		text("done"))
	res, err := runWith(t, fake, a, "hi", returnArguments, WithMaxToolCalls(1))
	if err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	if want := []string{"t:2"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v, want %v", rec.get(), want)
	}
	got := notFoundResults(t, fake)
	if len(got) != 3 || !got[0].IsError || got[1].IsError || got[1].Output != `"done-t"` || !got[2].IsError {
		t.Fatalf("results %+v", got)
	}
	for _, i := range []int{0, 2} {
		var out struct{ Error, Tool, Reason, Detail string }
		if err := json.Unmarshal([]byte(got[i].Output), &out); err != nil {
			t.Fatalf("result %d: %v", i, err)
		}
		if out.Error != "invalid tool arguments" || out.Tool != "t" || out.Reason == "" || out.Detail == "" {
			t.Errorf("result %d = %+v", i, out)
		}
		if strings.Contains(got[i].Output, "s3cret") {
			t.Errorf("result %d repeats argument values: %s", i, got[i].Output)
		}
	}
}

func TestInvalidArgumentsCorrectedOnNextTurn(t *testing.T) {
	rec := &recorder{}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "t")))
	fake := faketest.New(calls(call("1", "t", `{"n":"x"}`)), calls(call("2", "t", `{"n":3}`)), text("done"))
	res, err := runWith(t, fake, a, "hi", returnArguments)
	if err != nil || res.FinalOutput != "done" || !slices.Equal(rec.get(), []string{"t:3"}) {
		t.Fatalf("res=%v err=%v ran=%v", res, err, rec.get())
	}
}

func TestInvalidArgumentsCallIDCannotBeReused(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(logTool(t, &recorder{}, "t")))
	fake := faketest.New(calls(call("1", "t", `{"n":"x"}`)), calls(call("1", "t", `{"n":1}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi", returnArguments); !errors.Is(err, ErrDuplicateToolCall) {
		t.Fatalf("err = %v", err)
	}
}

func TestInvalidArgumentsLimitsStillFail(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(logTool(t, &recorder{}, "t")))
	big := `{"n":1,"pad":"` + strings.Repeat("x", tool.MaxArgumentsBytes) + `"}`
	fake := faketest.New(calls(call("1", "t", big)), text("done"))
	if _, err := runWith(t, fake, a, "hi", returnArguments); !errors.Is(err, tool.ErrLimitExceeded) {
		t.Fatalf("err = %v", err)
	}
}

func TestInvalidArgumentsInConcurrentBatch(t *testing.T) {
	rec := &recorder{}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(logTool(t, rec, "t")))
	fake := faketest.New(
		calls(call("1", "t", `{"n":1}`), call("2", "t", `{"n":"x"}`), call("3", "t", `{"n":3}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi", returnArguments, WithToolConcurrency(4)); err != nil {
		t.Fatal(err)
	}
	got := notFoundResults(t, fake)
	if len(got) != 3 || got[0].IsError || !got[1].IsError || got[2].IsError {
		t.Errorf("results %+v", got)
	}
	if r := rec.get(); len(r) != 2 {
		t.Errorf("ran %v", r)
	}
}

func TestInvalidAgentToolArguments(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
	fake := faketest.New(calls(call("1", "ask", `{"input":5}`)), text("done"))
	res, err := runWith(t, fake, a, "hi", returnArguments)
	if err != nil || res.FinalOutput != "done" || len(requestsFor(fake, "c")) != 0 {
		t.Fatalf("res=%v err=%v", res, err)
	}
	if got := notFoundResults(t, fake); len(got) != 1 || !got[0].IsError {
		t.Errorf("results %+v", got)
	}
}

func TestInvalidArgumentsInPausedBatch(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	batch := callsResp(fc("c1", "risky", `{"n":"x"}`), fc("c2", "risky", `{"n":2}`))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnArguments)
	ie := pausedRun(t, r, ag)
	if p := ie.State.Pending(); len(p) != 1 || p[0].CallID != "c2" {
		t.Fatalf("pending %+v", p)
	}
	if ie.State.cp.ToolCalls != 1 {
		t.Errorf("tool calls charged = %d, want 1", ie.State.cp.ToolCalls)
	}
	_ = ie.State.Approve("c2")
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	var loaded RunState
	if err := json.Unmarshal(data, &loaded); err != nil {
		t.Fatal(err)
	}

	t.Run("return error", func(t *testing.T) {
		var st RunState
		_ = json.Unmarshal(data, &st)
		fake := faketest.New(text("done"))
		res, err := mustRunner(t, WithProvider(fake), returnArguments).Resume(context.Background(), ag, &st)
		if err != nil || res.FinalOutput != "done" || !slices.Equal(rec.get(), []string{"risky:2"}) {
			t.Fatalf("res=%v err=%v ran=%v", res, err, rec.get())
		}
		if got := notFoundResults(t, fake); len(got) != 2 || !got[0].IsError || got[1].IsError {
			t.Errorf("results %+v", got)
		}
	})
	t.Run("fail", func(t *testing.T) {
		r := mustRunner(t, WithProvider(faketest.New(text("done"))))
		if _, err := r.Resume(context.Background(), ag, &loaded); !errors.Is(err, tool.ErrArguments) {
			t.Fatalf("err = %v", err)
		}
	})
}

// A call rejected before a pause stays rejected on resume, even if the Agent
// given to Resume (for example after a deploy) would now accept it.
func TestRejectedCallStaysRejectedOnResume(t *testing.T) {
	rec := &recorder{}
	strict := logTool(t, rec, "a") // "n" must be an integer
	lax, err := tool.FunctionOf("a", "a", json.RawMessage(`{"type":"object"}`),
		func(_ context.Context, _ map[string]any) (string, error) {
			rec.add("a:lax")
			return "ran", nil
		})
	if err != nil {
		t.Fatal(err)
	}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	paused := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(strict, risky))
	resumed := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(lax, risky))

	batch := callsResp(fc("c1", "a", `{"n":"bad"}`), fc("c2", "risky", `{"n":2}`))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnArguments, WithMaxToolCalls(1))
	ie := pausedRun(t, r, paused)
	_ = ie.State.Approve("c2")

	fake := faketest.New(text("done"))
	res, err := mustRunner(t, WithProvider(fake), returnArguments, WithMaxToolCalls(1)).
		Resume(context.Background(), resumed, ie.State)
	if err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	if want := []string{"risky:2"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v, want %v: the rejected call must not run", rec.get(), want)
	}
	if got := notFoundResults(t, fake); len(got) != 2 || !got[0].IsError {
		t.Errorf("results %+v", got)
	}
}

func TestRejectedCallsInStateJSON(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky))
	batch := callsResp(fc("c1", "risky", `{"n":"bad"}`), fc("c2", "risky", `{"n":2}`))
	ie := pausedRun(t, mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnArguments), ag)
	_ = ie.State.Approve("c2")
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"status":"rejected","rejection":`) {
		t.Fatalf("state JSON %s", data)
	}
	var loaded RunState
	if err := json.Unmarshal(data, &loaded); err != nil {
		t.Fatal(err)
	}
	again, _ := json.Marshal(&loaded)
	if string(again) != string(data) {
		t.Errorf("round trip changed the state:\n%s\n%s", data, again)
	}
	for name, f := range map[string]func(calls []map[string]any){
		"empty":           func(c []map[string]any) { c[0]["rejection"] = "" },
		"not json":        func(c []map[string]any) { c[0]["rejection"] = "x" },
		"no status":       func(c []map[string]any) { c[0]["status"] = "ready" },
		"needs call":      func(c []map[string]any) { c[1]["rejection"] = "{}" },
		"with a decision": func(c []map[string]any) { c[0]["decision"] = map[string]any{"approved": true} },
	} {
		var st RunState
		if err := json.Unmarshal(mutatePending(t, data, f), &st); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// A call rejected before a pause keeps the tool type it had then, even if the
// Agent given to Resume no longer has that tool or has it as another kind.
func TestRejectedCallKeepsItsToolTypeOnResume(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"))
	risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	paused := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
	asFunction, err := tool.FunctionOf("ask", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "ran", nil })
	if err != nil {
		t.Fatal(err)
	}
	for name, resumed := range map[string]*agent.Agent{
		"removed":     mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky)),
		"as function": mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky, asFunction)),
	} {
		t.Run(name, func(t *testing.T) {
			batch := callsResp(fc("c1", "ask", `{"input":5}`), fc("c2", "risky", `{"n":2}`))
			r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnArguments)
			ie := pausedRun(t, r, paused)
			_ = ie.State.Approve("c2")
			var st RunState
			data, _ := json.Marshal(ie.State)
			if err := json.Unmarshal(data, &st); err != nil {
				t.Fatal(err)
			}
			stream, err := mustRunner(t, WithProvider(faketest.New(text("done"))), returnArguments).
				ResumeStreamed(context.Background(), resumed, &st)
			if err != nil {
				t.Fatal(err)
			}
			types := map[string][]tool.Type{}
			for _, ev := range collect(stream) {
				if e, ok := ev.(ItemEvent); ok && (e.Name == ItemEventToolCalled || e.Name == ItemEventToolOutput) {
					id := ""
					if e.Item.ToolCall != nil {
						id = e.Item.ToolCall.ID
					} else if e.Item.ToolResult != nil {
						id = e.Item.ToolResult.CallID
					}
					types[id] = append(types[id], e.ToolType)
				}
			}
			if _, err := stream.Result(); err != nil {
				t.Fatal(err)
			}
			if got := types["c1"]; len(got) != 2 || got[0] != tool.TypeAgent || got[1] != tool.TypeAgent {
				t.Errorf("the rejected AgentTool call reported %v, want it as an agent tool both times", got)
			}
		})
	}
}

// A resume that fails on Arguments: AbortExecution leaves the state for a resume
// that can answer the call, and the answer is the one given before the pause.
func TestRejectedCallSurvivesAFailedResume(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky))
	batch := callsResp(fc("c1", "risky", `{"n":"bad"}`), fc("c2", "risky", `{"n":2}`))
	ie := pausedRun(t, mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnArguments), ag)
	_ = ie.State.Approve("c2")
	// The answer the first Run gave, as the model saw it.
	var want string
	{
		fake := faketest.New(faketest.Response{Response: batch}, text("done"))
		r := mustRunner(t, WithProvider(fake), returnArguments)
		if _, err := r.Run(context.Background(), mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(logTool(t, &recorder{}, "risky"))), items.UserMessage("go")); err != nil {
			t.Fatal(err)
		}
		want = notFoundResults(t, fake)[0].Output
	}
	st := ie.State
	if _, err := mustRunner(t, WithProvider(faketest.New(text("done")))).Resume(context.Background(), ag, st); !errors.Is(err, tool.ErrArguments) {
		t.Fatalf("err = %v", err)
	}
	if st.consumed {
		t.Fatal("a resume that ran nothing consumed the state")
	}
	fake := faketest.New(text("done"))
	if res, err := mustRunner(t, WithProvider(fake), returnArguments).Resume(context.Background(), ag, st); err != nil || res.FinalOutput != "done" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	if got := notFoundResults(t, fake); len(got) != 2 || got[0].Output != want || !got[0].IsError {
		t.Errorf("results %+v, want the first answer %q byte for byte", got, want)
	}
}

// One batch with a rejected, an unresolved, an approved, and a denied call.
func TestMixedBatchAfterResume(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	plain := logTool(t, rec, "plain")
	gated := logTool(t, rec, "gated", tool.WithIsEnabled(enabledIf(false)))
	ag := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky, plain, gated))
	batch := callsResp(
		fc("c1", "plain", `{"n":"bad"}`), fc("c2", "gated", `{"n":3}`),
		fc("c3", "risky", `{"n":4}`), fc("c4", "risky", `{"n":5}`), fc("c5", "plain", `{"n":6}`))
	opts := []Option{WithToolErrorPolicy(ToolErrorPolicy{Arguments: ReturnErrorToModel, NotFound: ReturnErrorToModel})}
	ie := pausedRun(t, mustRunner(t, append([]Option{WithProvider(faketest.New(faketest.Response{Response: batch}))}, opts...)...), ag)
	_ = ie.State.Approve("c3")
	_ = ie.State.Reject("c4", "no")
	data, _ := json.Marshal(ie.State)
	var st RunState
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	fake := faketest.New(text("done"))
	if _, err := mustRunner(t, append([]Option{WithProvider(fake)}, opts...)...).Resume(context.Background(), ag, &st); err != nil {
		t.Fatal(err)
	}
	got := notFoundResults(t, fake)
	if len(got) != 5 || !got[0].IsError || !got[1].IsError || got[2].IsError || !got[3].IsError || got[4].IsError {
		t.Fatalf("results %+v", got)
	}
	if want := []string{"risky:4", "plain:6"}; !slices.Equal(rec.get(), want) {
		t.Errorf("ran %v, want %v", rec.get(), want)
	}
	if !strings.Contains(got[0].Output, "invalid tool arguments") || !strings.Contains(got[1].Output, "tool not found") {
		t.Errorf("answers %q, %q", got[0].Output, got[1].Output)
	}
}

func TestRejectedAndUnresolvedOnOneCallIsInvalid(t *testing.T) {
	risky := logTool(t, &recorder{}, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	gated := logTool(t, &recorder{}, "gated", tool.WithIsEnabled(enabledIf(false)))
	ag := mustAgent(t, "x", agent.WithModel("m"), agent.WithTools(risky, gated))
	batch := callsResp(fc("c1", "gated", `{"n":1}`), fc("c2", "risky", `{"n":2}`))
	ie := pausedRun(t, mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnNotFound), ag)
	_ = ie.State.Approve("c2")
	data, _ := json.Marshal(ie.State)
	s := string(data)
	if !strings.Contains(s, `"status":"unresolved"`) {
		t.Fatalf("state JSON %s", s)
	}
	mutated := mutatePending(t, data, func(c []map[string]any) { c[0]["rejection"] = "{}" })
	var st RunState
	if err := json.Unmarshal(mutated, &st); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("one call both rejected and unresolved: %v", err)
	}
}
