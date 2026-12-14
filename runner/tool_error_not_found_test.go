package runner

import (
	"context"
	"encoding/json"
	"errors"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

var returnNotFound = WithToolErrorPolicy(ToolErrorPolicy{NotFound: ReturnErrorToModel})

// notFoundResults returns the tool results of the last request fake received.
func notFoundResults(t *testing.T, fake *faketest.Provider) []items.FunctionResult {
	t.Helper()
	reqs := fake.Requests()
	if len(reqs) == 0 {
		t.Fatal("no request")
	}
	var out []items.FunctionResult
	for _, it := range reqs[len(reqs)-1].Items {
		if it.Kind == items.ItemToolResult {
			out = append(out, *it.ToolResult)
		}
	}
	return out
}

// --- 1.2 execution ---

func TestUnknownToolDefaultFails(t *testing.T) {
	ran := 0
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(ranTool(t, "a", "A", &ran)))
	fake := faketest.New(calls(call("1", "a", `{}`), call("2", "nope", `{}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi"); !errors.Is(err, ErrToolNotFound) || ran != 0 {
		t.Fatalf("err=%v ran=%d", err, ran)
	}
}

func TestUnknownToolAnsweredWithError(t *testing.T) {
	ran := 0
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(ranTool(t, "a", "A", &ran)))
	fake := faketest.New(
		calls(call("1", "nope", `{"secret":"s3"}`), call("2", "a", `{}`), call("3", `we"ird`, `{}`)),
		text("done"))
	log := &hookLog{}
	res, err := runWith(t, fake, a, "hi", returnNotFound, WithMaxToolCalls(1), WithRunHooks(log.hooks("R")))
	if err != nil || res.FinalOutput != "done" || ran != 1 {
		t.Fatalf("res=%v err=%v ran=%d", res, err, ran)
	}
	got := notFoundResults(t, fake)
	want := []items.FunctionResult{
		{CallID: "1", Output: `{"error":"tool not found","tool":"nope"}`, IsError: true},
		{CallID: "2", Output: `"A"`},
		{CallID: "3", Output: `{"error":"tool not found","tool":"we\"ird"}`, IsError: true},
	}
	if len(got) != len(want) {
		t.Fatalf("results %+v", got)
	}
	for i := range want {
		if got[i].CallID != want[i].CallID || got[i].Output != want[i].Output || got[i].IsError != want[i].IsError {
			t.Errorf("result %d = %+v, want %+v", i, got[i], want[i])
		}
		if !json.Valid([]byte(got[i].Output)) && got[i].IsError {
			t.Errorf("result %d is not JSON", i)
		}
		if strings.Contains(got[i].Output, "s3") {
			t.Errorf("result %d repeats the arguments", i)
		}
	}
	var tools []string
	for _, e := range log.entries() {
		if strings.Contains(e, "tool_") {
			tools = append(tools, e)
		}
	}
	if want := []string{"R d0 A tool_start a function", `R d0 A tool_end a function "A"`}; !slices.Equal(tools, want) {
		t.Errorf("tool hooks %v, want %v", tools, want)
	}
}

func TestOnlyUnknownCalls(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "y", `{}`)), text("done"))
	res, err := runWith(t, fake, a, "hi", returnNotFound)
	if err != nil || res.FinalOutput != "done" || len(notFoundResults(t, fake)) != 2 {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

func TestUnknownCallIDCannotBeReused(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	fake := faketest.New(calls(call("1", "x", `{}`)), calls(call("1", "x", `{}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi", returnNotFound); !errors.Is(err, ErrDuplicateToolCall) {
		t.Fatalf("err = %v", err)
	}
}

func TestDisabledOperationsAnsweredWithError(t *testing.T) {
	t.Run("tool", func(t *testing.T) {
		ran := 0
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(
			ranTool(t, "a", "A", &ran),
			gatedTool(t, "b", "B", tool.WithIsEnabled(enabledIf(false)),
				tool.WithNeedsApproval(tool.RequireApproval()))))
		fake := faketest.New(calls(call("1", "a", `{}`), call("2", "b", `{}`)), text("done"))
		res, err := runWith(t, fake, a, "hi", returnNotFound)
		if err != nil || res.FinalOutput != "done" || ran != 1 {
			t.Fatalf("res=%v err=%v ran=%d", res, err, ran)
		}
		if got := notFoundResults(t, fake); got[1].Output != `{"error":"tool not found","tool":"b"}` {
			t.Errorf("results %+v", got)
		}
	})
	t.Run("handoff", func(t *testing.T) {
		dest := mustAgent(t, "Billing", agent.WithModel("b"))
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(dest, agent.WithHandoffIsEnabled(enabledIf(false)))))
		fake := faketest.New(calls(call("h", "transfer_to_billing", `{}`)), text("done"))
		res, err := runWith(t, fake, a, "hi", returnNotFound)
		if err != nil || res.LastAgent != a || len(requestsFor(fake, "b")) != 0 {
			t.Fatalf("res=%v err=%v", res, err)
		}
	})
	t.Run("agent tool reported as function", func(t *testing.T) {
		child := mustAgent(t, "C", agent.WithModel("c"))
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithAgentTools(
			mustAgentTool(t, child, agent.WithAgentToolName("ask"), agent.WithAgentToolIsEnabled(enabledIf(false)))))
		fake := faketest.New(calls(call("1", "ask", `{"input":"x"}`)), text("done"))
		var types []tool.Type
		stream, err := mustRunner(t, WithProvider(fake), returnNotFound).RunStreamed(context.Background(), a, items.UserMessage("hi"))
		if err != nil {
			t.Fatal(err)
		}
		for ev := range stream.Events() {
			if ie, ok := ev.(ItemEvent); ok && ie.ToolType != "" {
				types = append(types, ie.ToolType)
			}
		}
		if _, err := stream.Result(); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(types, []tool.Type{tool.TypeFunction, tool.TypeFunction}) || len(requestsFor(fake, "c")) != 0 {
			t.Errorf("types %v", types)
		}
	})
}

func TestUnknownCallWithHandoffStillRejected(t *testing.T) {
	dest := mustAgent(t, "B", agent.WithModel("b"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(dest)))
	fake := faketest.New(calls(call("h", "transfer_to_b", `{}`), call("2", "nope", `{}`)))
	if _, err := runWith(t, fake, a, "hi", returnNotFound); !errors.Is(err, agent.ErrAmbiguousHandoff) {
		t.Fatalf("err = %v", err)
	}
}

func TestUnknownCallsInConcurrentBatch(t *testing.T) {
	var ran atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "a", &ran)))
	t.Run("one resolved call runs sequentially", func(t *testing.T) {
		fake := faketest.New(calls(call("1", "x", `{}`), call("2", "a", `{}`)), text("done"))
		exec, s := newExec(AbortExecution, countingTool(t, "a", &ran))
		exec.policy.NotFound = ReturnErrorToModel
		p, err := exec.prepareBatch([]items.FunctionCall{call("1", "x", `{}`), call("2", "a", `{}`)}, s, nil)
		if err != nil || exec.runsConcurrently(p, 4) {
			t.Fatalf("err=%v concurrent=%v", err, exec.runsConcurrently(p, 4))
		}
		if _, err := runWith(t, fake, a, "hi", returnNotFound, WithToolConcurrency(4)); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("concurrent", func(t *testing.T) {
		fake := faketest.New(
			calls(call("1", "a", `{}`), call("2", "x", `{}`), call("3", "a", `{}`)), text("done"))
		res, err := runWith(t, fake, a, "hi", returnNotFound, WithToolConcurrency(4))
		if err != nil || res.FinalOutput != "done" {
			t.Fatal(err)
		}
		got := notFoundResults(t, fake)
		if len(got) != 3 || got[0].Output != `"ok"` || !got[1].IsError || got[2].Output != `"ok"` || ran.Load() != 3 {
			t.Errorf("results %+v", got)
		}
		buf := make([]byte, 1<<20)
		faketest.AssertNoSDKGoroutines(t, string(buf[:runtime.Stack(buf, true)]))
	})
}

func TestBuiltInBehaviorsSkipUnknownResults(t *testing.T) {
	ran := 0
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(ranTool(t, "a", "A", &ran)),
		agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	fake := faketest.New(calls(call("1", "x", `{}`), call("2", "a", `{}`)))
	res, err := runWith(t, fake, a, "hi", returnNotFound)
	if err != nil || res.FinalOutput != "A" {
		t.Fatalf("res=%v err=%v", res, err)
	}
}

// --- 1.3 resume ---

func TestUnknownCallsInPausedBatch(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	gated := logTool(t, rec, "gated", tool.WithIsEnabled(enabledIf(false)))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky, gated))
	batch := callsResp(fc("c1", "nope", `{}`), fc("c2", "risky", `{"n":2}`), fc("c3", "gated", `{"n":3}`))
	pause := func(t *testing.T) *RunState {
		t.Helper()
		r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: batch})), returnNotFound)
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
		if strings.Count(string(data), `"status":"unresolved"`) != 2 {
			t.Errorf("state JSON %s", data)
		}
		var loaded RunState
		if err := json.Unmarshal(data, &loaded); err != nil {
			t.Fatal(err)
		}
		again, _ := json.Marshal(&loaded)
		if string(again) != string(data) {
			t.Errorf("round trip changed the state:\n%s\n%s", data, again)
		}
		return &loaded
	}

	t.Run("return error", func(t *testing.T) {
		st := pause(t)
		fake := faketest.New(text("done"))
		res, err := mustRunner(t, WithProvider(fake), returnNotFound).Resume(context.Background(), ag, st)
		if err != nil || res.FinalOutput != "done" {
			t.Fatalf("res=%v err=%v", res, err)
		}
		// The disabled tool stays unresolved: its handler never runs.
		if want := []string{"risky:2"}; !slices.Equal(rec.get(), want) {
			t.Errorf("ran %v", rec.get())
		}
		got := notFoundResults(t, fake)
		if len(got) != 3 || !got[0].IsError || got[1].IsError || got[2].Output != `{"error":"tool not found","tool":"gated"}` {
			t.Errorf("results %+v", got)
		}
	})
	t.Run("fail", func(t *testing.T) {
		st := pause(t)
		r := mustRunner(t, WithProvider(faketest.New(text("done"))))
		if _, err := r.Resume(context.Background(), ag, st); !errors.Is(err, ErrInvalidRunState) || !errors.Is(err, ErrToolNotFound) {
			t.Fatalf("err = %v", err)
		}
		if st.consumed {
			t.Error("state not released")
		}
	})
	t.Run("malformed unresolved list", func(t *testing.T) {
		st := pause(t)
		data, _ := json.Marshal(st)
		for name, f := range map[string]func(calls []map[string]any){
			"decided":    func(c []map[string]any) { c[1]["status"] = "unresolved" },
			"agent tool": func(c []map[string]any) { c[0]["type"] = "agent" },
		} {
			var loaded RunState
			if err := json.Unmarshal(mutatePending(t, data, f), &loaded); !errors.Is(err, ErrInvalidRunState) {
				t.Errorf("%s: %v", name, err)
			}
		}
	})
}
