package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// describe renders events compactly for order assertions.
func describe(evs []StreamEvent) []string {
	out := make([]string, 0, len(evs))
	for _, ev := range evs {
		switch e := ev.(type) {
		case AgentUpdatedEvent:
			out = append(out, "agent:"+e.Agent.Name())
		case RawModelEvent:
			out = append(out, "raw:"+e.Event.Delta)
		case ItemEvent:
			s := "item:" + string(e.Name)
			switch e.Item.Kind {
			case items.ItemAssistant, items.ItemRefusal:
				s += ":" + e.Item.Text
			case items.ItemReasoning:
				s += ":" + e.Item.ID
			case items.ItemProvider:
				s += ":" + e.Item.Provider.Type
			case items.ItemToolCall:
				s += ":" + e.Item.ToolCall.ID
			case items.ItemToolResult:
				s += ":" + e.Item.ToolResult.CallID
				if e.Item.ToolResult.IsError {
					s += ":error"
				}
			}
			if e.ToolType != "" {
				s += ":" + string(e.ToolType)
			}
			out = append(out, s)
		case RunFinishedEvent:
			if e.Err != nil {
				out = append(out, "finished:error")
			} else {
				out = append(out, "finished:"+e.Result.FinalOutput)
			}
		}
	}
	return out
}

func mustStream(t *testing.T, r *Runner, a *agent.Agent, input string) *RunStream {
	t.Helper()
	s, err := r.RunStreamed(context.Background(), a, items.UserMessage(input))
	if err != nil {
		t.Fatalf("RunStreamed: %v", err)
	}
	return s
}

func collect(s *RunStream) []StreamEvent {
	var evs []StreamEvent
	for ev := range s.Events() {
		evs = append(evs, ev)
	}
	return evs
}

func assertOrder(t *testing.T, evs []StreamEvent, want ...string) {
	t.Helper()
	if got := describe(evs); strings.Join(got, " | ") != strings.Join(want, " | ") {
		t.Fatalf("events:\n got  %s\n want %s", strings.Join(got, " | "), strings.Join(want, " | "))
	}
}

// itemEvents returns the items of all item events, in order.
func itemEvents(evs []StreamEvent) []items.Item {
	var out []items.Item
	for _, ev := range evs {
		if e, ok := ev.(ItemEvent); ok {
			out = append(out, e.Item)
		}
	}
	return out
}

func failingTool(t *testing.T, name string) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "", errors.New("handler broke") })
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

// --- 4.1 provider selection ---

func TestStreamNonStreamingRunNeverStreams(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("a", "b"), faketest.TextStream("c"))
	r := mustRunner(t, WithProvider(f))
	a := mustAgent(t, "A", agent.WithModel("m"))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(session.NewMemory())); err != nil {
		t.Fatal(err)
	}
	if g, s, _ := f.Counts(); g != 2 || s != 0 {
		t.Fatalf("generates %d streams %d", g, s)
	}
}

// --- 4.3 event order ---

func TestStreamTextDeltas(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("Hel", "lo", "!"))
	r := mustRunner(t, WithProvider(f))
	a := mustAgent(t, "A", agent.WithModel("m"))
	s := mustStream(t, r, a, "hi")
	evs := collect(s)
	assertOrder(t, evs, "agent:A", "raw:Hel", "raw:lo", "raw:!", "item:message_output_created:Hello!", "finished:Hello!")
	res, err := s.Result()
	if err != nil || res.FinalOutput != "Hello!" || res.Turns != 1 || res.LastAgent != a {
		t.Fatalf("%+v %v", res, err)
	}
	if raw := evs[1].(RawModelEvent); raw.AgentID != a.ID() || raw.Event.Kind != model.StreamTextDelta {
		t.Fatalf("raw event = %+v", raw)
	}
	if fin := evs[len(evs)-1].(RunFinishedEvent); fin.Result != res {
		t.Fatal("finished event and Result differ")
	}
}

func TestStreamValidationIsSynchronous(t *testing.T) {
	f := faketest.NewStreaming()
	r := mustRunner(t, WithProvider(f))
	//lint:ignore SA1012 a nil context is the case under test
	if s, err := r.RunStreamed(nil, mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("hi")); s != nil || !errors.Is(err, ErrInvalidConfig) { //nolint:staticcheck // nil context under test
		t.Fatalf("nil ctx: %v %v", s, err)
	}
	bad := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(agent.NewRef("ghost"))))
	if _, err := r.RunStreamed(context.Background(), bad, items.UserMessage("hi")); !errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("invalid graph: %v", err)
	}
	// Never consumed: nothing runs.
	mustStream(t, r, mustAgent(t, "B", agent.WithModel("m")), "hi")
	if g, st, _ := f.Counts(); g+st != 0 {
		t.Fatal("provider called without consumption")
	}
}

func TestStreamToolsAcrossTurns(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fnTool := faketest.Stream{
		Deltas: []model.StreamEvent{
			{Kind: model.StreamTextDelta, Delta: "Checking"},
			{Kind: model.StreamFunctionCallArgumentsDelta, OutputIndex: 1, CallID: "c1", Delta: "{"},
			{Kind: model.StreamFunctionCallArgumentsDelta, OutputIndex: 1, CallID: "c1", Delta: "}"},
		},
		Response: model.Response{Output: []model.Output{
			{Kind: model.OutputText, Text: ptr("Checking")},
			{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "t", Arguments: json.RawMessage(`{}`)}},
			{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "c2", Name: "t", Arguments: json.RawMessage(`{}`)}},
		}},
	}
	f := faketest.NewStreaming(fnTool, faketest.TextStream("done"))
	var ranDuringDeltas atomic.Int32
	f.OnYield = func(ev model.StreamEvent) {
		if ev.Kind == model.StreamFunctionCallArgumentsDelta {
			ranDuringDeltas.Add(n.Load())
		}
	}
	r := mustRunner(t, WithProvider(f))
	s := mustStream(t, r, a, "go")
	evs := collect(s)
	assertOrder(t, evs, "agent:A", "raw:Checking", "raw:{", "raw:}",
		"item:message_output_created:Checking",
		"item:tool_called:c1:function", "item:tool_called:c2:function",
		"item:tool_output:c1:function", "item:tool_output:c2:function",
		"raw:done", "item:message_output_created:done", "finished:done")
	if ranDuringDeltas.Load() != 0 || n.Load() != 2 {
		t.Fatalf("handler ran before completion (%d) or wrong count (%d)", ranDuringDeltas.Load(), n.Load())
	}
	if res, _ := s.Result(); res.Turns != 2 || res.RootTurns != 2 {
		t.Fatalf("turns %+v", res)
	}
}

func ptr(s string) *string { return &s }

func TestStreamRejectedBatchEmitsNoItems(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(weatherTool(t, nil)))
	f := faketest.NewStreaming(faketest.Stream{
		Deltas:   []model.StreamEvent{{Kind: model.StreamFunctionCallArgumentsDelta, Delta: "{}"}},
		Response: faketest.CallsResponse(call("c1", "get_weather", `{"city":"Oslo"}`), call("c2", "get_weather", `{"city":""}`)),
	})
	s := mustStream(t, mustRunner(t, WithProvider(f)), a, "go")
	evs := collect(s)
	assertOrder(t, evs, "agent:A", "raw:{}", "finished:error")
	if _, err := s.Result(); !errors.Is(err, tool.ErrArguments) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamAmbiguousHandoffEmitsNothing(t *testing.T) {
	var na, nb atomic.Int32
	a, _ := pair(t, &na, &nb)
	f := faketest.NewStreaming(faketest.CallsStream(hcall("h1", "transfer_to_b"), call("c1", "a_tool", `{}`)))
	s := mustStream(t, mustRunner(t, WithProvider(f)), a, "go")
	assertOrder(t, collect(s), "agent:A", "finished:error")
	if _, err := s.Result(); !errors.Is(err, agent.ErrAmbiguousHandoff) || na.Load() != 0 {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamRejectedFinalResponseAfterDeltas(t *testing.T) {
	f := faketest.NewStreaming(faketest.Stream{
		Deltas:   faketest.TextDeltas("a", "b"),
		Response: model.Response{Output: []model.Output{{Kind: model.OutputText, Text: ptr("a")}, {Kind: model.OutputText, Text: ptr("b")}}},
	})
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	assertOrder(t, collect(s), "agent:A", "raw:a", "raw:b", "finished:error")
	if _, err := s.Result(); !errors.Is(err, model.ErrInvalidResponse) || errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamMalformedStream(t *testing.T) {
	f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("a"), NoCompletion: true})
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	assertOrder(t, collect(s), "agent:A", "raw:a", "finished:error")
	if _, err := s.Result(); !errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamHandoff(t *testing.T) {
	var na, nb atomic.Int32
	a, b := pair(t, &na, &nb)
	f := faketest.NewStreaming(faketest.CallsStream(hcall("h1", "transfer_to_b")), faketest.TextStream("B", " here"))
	s := mustStream(t, mustRunner(t, WithProvider(f)), a, "go")
	evs := collect(s)
	assertOrder(t, evs, "agent:A", "item:handoff_requested:h1", "item:handoff_occurred:h1", "agent:B",
		"raw:B", "raw: here", "item:message_output_created:B here", "finished:B here")
	reqB := f.Requests()[1]
	if reqB.Model != "model-b" || reqB.Instructions != "be B" || len(reqB.Tools) != 1 || reqB.Tools[0].Name != "b_tool" {
		t.Fatalf("destination request = %+v", reqB)
	}
	if res, _ := s.Result(); res.LastAgent != b || res.AgentID != b.ID() || res.RootTurns != 2 {
		t.Fatalf("result = %+v", res)
	}
	if e := evs[3].(AgentUpdatedEvent); e.Agent != b {
		t.Fatal("agent update does not carry destination")
	}
	if raw := evs[4].(RawModelEvent); raw.AgentID != b.ID() {
		t.Fatal("delta not attributed to destination")
	}
}

func TestStreamHandoffOnLastTurn(t *testing.T) {
	var na, nb atomic.Int32
	a, _ := pair(t, &na, &nb)
	f := faketest.NewStreaming(faketest.CallsStream(hcall("h1", "transfer_to_b")))
	s := mustStream(t, mustRunner(t, WithProvider(f), WithMaxTurns(1)), a, "go")
	assertOrder(t, collect(s), "agent:A", "item:handoff_requested:h1", "item:handoff_occurred:h1", "agent:B", "finished:error")
	if _, err := s.Result(); !errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("err = %v", err)
	}
	if _, st, _ := f.Counts(); st != 1 {
		t.Fatalf("destination invoked: %d streams", st)
	}
}

func TestStreamConsumerMutationIsolation(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	f := faketest.NewStreaming(faketest.CallsStream(call("c1", "t", `{"k":1}`)), faketest.TextStream("done"))
	s := mustStream(t, mustRunner(t, WithProvider(f)), a, "go")
	for ev := range s.Events() {
		if e, ok := ev.(ItemEvent); ok && e.Item.ToolCall != nil {
			e.Item.ToolCall.Arguments[2] = 'X'
			e.Item.ToolCall.ID = "mut"
		}
	}
	req := f.Requests()[1]
	if c := req.Items[1].ToolCall; c.ID != "c1" || string(c.Arguments) != `{"k":1}` {
		t.Fatalf("history mutated by consumer: %+v", c)
	}
}

// --- 4.4 lifecycle ---

func TestStreamBreakStopsRun(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("x"), Response: faketest.CallsResponse(call("c1", "t", `{}`))}, faketest.TextStream("never"))
	s := mustStream(t, mustRunner(t, WithProvider(f)), a, "go")
	for ev := range s.Events() {
		if _, ok := ev.(ItemEvent); ok {
			break // first item event: tool_called c1
		}
	}
	if n.Load() != 0 {
		t.Fatal("tool ran after consumer stopped")
	}
	if g, st, c := f.Counts(); g != 0 || st != 1 || c != 1 {
		t.Fatalf("generates %d streams %d cleanups %d", g, st, c)
	}
	if res, err := s.Result(); res != nil || !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("%v %v", res, err)
	}
}

func TestStreamBreakDuringDeltasReleasesProvider(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("a", "b", "c"))
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	for ev := range s.Events() {
		if _, ok := ev.(RawModelEvent); ok {
			break
		}
	}
	if _, _, c := f.Counts(); c != 1 {
		t.Fatal("provider stream not released")
	}
	if _, err := s.Result(); !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamPanicReleasesProvider(t *testing.T) {
	f := faketest.NewStreaming(faketest.TextStream("a", "b"))
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	func() {
		defer func() { _ = recover() }()
		for ev := range s.Events() {
			if _, ok := ev.(RawModelEvent); ok {
				panic("consumer bug")
			}
		}
	}()
	if _, _, c := f.Counts(); c != 1 {
		t.Fatal("provider cleanup did not run on panic")
	}
	if _, err := s.Result(); !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamCancellationMidStream(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("a"), WaitForCancel: true}, faketest.TextStream("never"))
	s, _ := mustRunner(t, WithProvider(f)).RunStreamed(ctx, mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("go"))
	for ev := range s.Events() {
		if _, ok := ev.(RawModelEvent); ok {
			cancel()
		}
	}
	_, err := s.Result()
	if !errors.Is(err, context.Canceled) || strings.Contains(err.Error(), "model provider failed") {
		t.Fatalf("err = %v", err)
	}
	if _, st, _ := f.Counts(); st != 1 {
		t.Fatal("a new model call started after cancellation")
	}
}

func TestStreamCancellationDuringTool(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var second atomic.Int32
	cancelling, _ := tool.FunctionOf("cancel", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { cancel(); return "ok", nil })
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(cancelling, countingTool(t, "t", &second)))
	f := faketest.NewStreaming(faketest.CallsStream(call("c1", "cancel", `{}`), call("c2", "t", `{}`)))
	s, _ := mustRunner(t, WithProvider(f)).RunStreamed(ctx, a, items.UserMessage("go"))
	collect(s)
	if _, err := s.Result(); !errors.Is(err, context.Canceled) || second.Load() != 0 {
		t.Fatalf("err = %v, second ran %d", err, second.Load())
	}
}

func TestStreamSlowConsumerBackpressure(t *testing.T) {
	var (
		mu  sync.Mutex
		log []string
	)
	add := func(s string) { mu.Lock(); log = append(log, s); mu.Unlock() }
	f := faketest.NewStreaming(faketest.TextStream("a", "b", "c"))
	f.OnYield = func(ev model.StreamEvent) { add("send:" + ev.Kind + ev.Delta) }
	f.AfterYield = func(ev model.StreamEvent) { add("resume:" + ev.Kind + ev.Delta) }
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	for ev := range s.Events() {
		if e, ok := ev.(RawModelEvent); ok {
			runtime.Gosched()
			add("handled:" + e.Event.Kind + e.Event.Delta)
		}
	}
	want := []string{
		"send:text_deltaa", "handled:text_deltaa", "resume:text_deltaa",
		"send:text_deltab", "handled:text_deltab", "resume:text_deltab",
		"send:text_deltac", "handled:text_deltac", "resume:text_deltac",
		"send:completed", "resume:completed",
	}
	if !reflect.DeepEqual(log, want) {
		t.Fatalf("interleaving:\n got  %v\n want %v", log, want)
	}
}

func TestStreamProviderErrorMidStream(t *testing.T) {
	boom := errors.New("connection reset")
	f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("a"), Err: boom})
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	assertOrder(t, collect(s), "agent:A", "raw:a", "finished:error")
	if res, err := s.Result(); res != nil || !errors.Is(err, boom) || errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("%v %v", res, err)
	}
}

func TestStreamTurnLimits(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))

	f := faketest.NewStreaming(faketest.CallsStream(call("c1", "t", `{}`)), faketest.TextStream("never"))
	s := mustStream(t, mustRunner(t, WithProvider(f), WithMaxTurns(1), WithMaxTotalTurns(5)), a, "go")
	collect(s)
	if _, err := s.Result(); !errors.Is(err, ErrMaxTurnsExceeded) || errors.Is(err, ErrTotalTurnsExceeded) {
		t.Fatalf("local: %v", err)
	}

	f = faketest.NewStreaming(faketest.CallsStream(call("c1", "t", `{}`)), faketest.TextStream("never"))
	s = mustStream(t, mustRunner(t, WithProvider(f), WithMaxTurns(5), WithMaxTotalTurns(1), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})), a, "go")
	collect(s)
	if _, err := s.Result(); !errors.Is(err, ErrTotalTurnsExceeded) {
		t.Fatalf("total: %v", err)
	}
	if _, st, _ := f.Counts(); st != 1 {
		t.Fatal("stream started beyond the limit")
	}

	// A failed stream consumes its turn.
	f = faketest.NewStreaming(faketest.Stream{Err: errors.New("x")})
	s = mustStream(t, mustRunner(t, WithProvider(f), WithMaxTurns(1)), a, "go")
	collect(s)
	if _, err := s.Result(); err == nil || errors.Is(err, ErrMaxTurnsExceeded) {
		t.Fatalf("failed stream: %v", err)
	}
}

func TestStreamToolErrorResult(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(failingTool(t, "bad")))
	f := faketest.NewStreaming(faketest.CallsStream(call("c1", "bad", `{}`)), faketest.TextStream("recovered"))
	s := mustStream(t, mustRunner(t, WithProvider(f), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})), a, "go")
	assertOrder(t, collect(s), "agent:A", "item:tool_called:c1:function", "item:tool_output:c1:error:function",
		"raw:recovered", "item:message_output_created:recovered", "finished:recovered")

	f = faketest.NewStreaming(faketest.CallsStream(call("c1", "bad", `{}`)))
	s = mustStream(t, mustRunner(t, WithProvider(f)), a, "go")
	assertOrder(t, collect(s), "agent:A", "item:tool_called:c1:function", "finished:error")
	if _, err := s.Result(); !errors.Is(err, tool.ErrExecution) {
		t.Fatalf("abort: %v", err)
	}
}

func TestStreamSemanticOnlyProvider(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	fake := faketest.New(calls(call("c1", "t", `{}`)), text("done"))
	s := mustStream(t, mustRunner(t, WithProvider(fake)), a, "go")
	assertOrder(t, collect(s), "agent:A", "item:tool_called:c1:function", "item:tool_output:c1:function",
		"item:message_output_created:done", "finished:done")
}

func TestStreamDoesNotStartGoroutines(t *testing.T) {
	var stacks string
	f := faketest.NewStreaming(faketest.TextStream("a", "b"))
	f.OnYield = func(model.StreamEvent) {
		if stacks == "" {
			buf := make([]byte, 1<<20)
			stacks = string(buf[:runtime.Stack(buf, true)])
		}
	}
	s := mustStream(t, mustRunner(t, WithProvider(f)), mustAgent(t, "A", agent.WithModel("m")), "go")
	for ev := range s.Events() {
		if _, ok := ev.(RawModelEvent); ok {
			buf := make([]byte, 1<<20)
			faketest.AssertNoSDKGoroutines(t, string(buf[:runtime.Stack(buf, true)]))
		}
	}
	faketest.AssertNoSDKGoroutines(t, stacks)
}

// --- 4.5 AgentTools ---

func TestStreamAgentTool(t *testing.T) {
	f := newFamily(t)
	// Script in call order: parent stream, child Generate ×2, parent stream.
	sp := faketest.NewStreaming(
		faketest.CallsStream(atcall("p1", "ask_c", "delegated")),
		faketest.Stream{Response: faketest.CallsResponse(call("c1", "c_tool", `{}`))},
		faketest.Stream{Response: faketest.TextResponse("child answer")},
		faketest.TextStream("parent", " done"),
	)
	s := mustStream(t, mustRunner(t, WithProvider(sp)), f.p, "hi")
	evs := collect(s)
	assertOrder(t, evs, "agent:P", "item:tool_called:p1:agent", "item:tool_output:p1:agent",
		"raw:parent", "raw: done", "item:message_output_created:parent done", "finished:parent done")
	out := itemEvents(evs)[1].ToolResult.Output
	if !strings.Contains(out, "child answer") || f.cTool.Load() != 1 {
		t.Fatalf("child result %q, child tool %d", out, f.cTool.Load())
	}
	if g, st, _ := sp.Counts(); g != 2 || st != 2 {
		t.Fatalf("child must use Generate: generates %d streams %d", g, st)
	}
	res, _ := s.Result()
	if res.Turns != 4 || res.RootTurns != 2 {
		t.Fatalf("turns %d/%d", res.Turns, res.RootTurns)
	}
}

// --- 4.6 equivalence and concurrency ---

func TestStreamEquivalence(t *testing.T) {
	var na, nb atomic.Int32
	b := mustAgent(t, "B", agent.WithModel("model-b"), agent.WithInstructions("be B"),
		agent.WithTools(countingTool(t, "b_tool", &nb), failingTool(t, "b_bad")))
	child := mustAgent(t, "C", agent.WithModel("c"))
	a := mustAgent(t, "A", agent.WithModel("model-a"), agent.WithInstructions("be A"),
		agent.WithTools(countingTool(t, "a_tool", &na)), agent.WithHandoffs(agent.HandoffTo(b)),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
	script := func() []faketest.Stream {
		return []faketest.Stream{
			{Deltas: faketest.TextDeltas("thinking"), Response: model.Response{Output: []model.Output{
				{Kind: model.OutputText, Text: ptr("thinking")},
				{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "t1", Name: "a_tool", Arguments: json.RawMessage(`{}`)}},
				{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{ID: "t2", Name: "ask_c", Arguments: json.RawMessage(`{"input":"q"}`)}},
			}}},
			{Response: faketest.TextResponse("child says hi")}, // child, via Generate in both modes
			faketest.CallsStream(hcall("h1", "transfer_to_b")),
			faketest.CallsStream(call("t3", "b_tool", `{}`), call("t4", "b_bad", `{}`)),
			faketest.TextStream("final ", "answer"),
		}
	}
	opts := func(p model.Provider) []Option {
		return []Option{WithProvider(p), WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel})}
	}

	plain := faketest.NewStreaming(script()...)
	want, err := mustRunner(t, opts(plain)...).Run(context.Background(), a, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	streamed := faketest.NewStreaming(script()...)
	s := mustStream(t, mustRunner(t, opts(streamed)...), a, "go")
	evs := collect(s)
	got, err := s.Result()
	if err != nil {
		t.Fatal(err)
	}
	if got.FinalOutput != want.FinalOutput || got.AgentID != want.AgentID || got.LastAgent != want.LastAgent ||
		got.Turns != want.Turns || got.RootTurns != want.RootTurns {
		t.Fatalf("results differ:\n stream %+v\n plain  %+v", got, want)
	}
	if !reflect.DeepEqual(plain.Requests(), streamed.Requests()) {
		t.Fatal("model requests differ between modes")
	}
	// Item events reproduce the root history after the user input.
	reqs := streamed.Requests()
	last := reqs[len(reqs)-1].Items
	history := append(items.Clone(last[1:]), assistantItem("final answer"))
	if !reflect.DeepEqual(itemEvents(evs), history) {
		t.Fatalf("item events %s\n history %s", kinds(itemEvents(evs)), kinds(history))
	}
}

// echoStreamer streams the last user input back in two chunks.
type echoStreamer struct{}

func (echoStreamer) Generate(_ context.Context, req model.Request) (model.Response, error) {
	return faketest.TextResponse(req.Items[len(req.Items)-1].Text), nil
}

func (echoStreamer) GenerateStream(_ context.Context, req model.Request) iter.Seq2[model.StreamEvent, error] {
	in := req.Items[len(req.Items)-1].Text
	return func(yield func(model.StreamEvent, error) bool) {
		half := len(in) / 2
		for _, d := range []string{in[:half], in[half:]} {
			runtime.Gosched()
			if !yield(model.StreamEvent{Kind: model.StreamTextDelta, Delta: d}, nil) {
				return
			}
		}
		resp := faketest.TextResponse(in)
		yield(model.StreamEvent{Kind: model.StreamCompleted, Response: &resp}, nil)
	}
}

func TestStreamConcurrentRuns(t *testing.T) {
	r := mustRunner(t, WithProvider(echoStreamer{}))
	a := mustAgent(t, "A", agent.WithModel("m"))
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in := fmt.Sprintf("input-%d", i)
			s := mustStream(t, r, a, in)
			var deltas strings.Builder
			for ev := range s.Events() {
				if e, ok := ev.(RawModelEvent); ok {
					deltas.WriteString(e.Event.Delta)
				}
			}
			res, err := s.Result()
			if err != nil || res.FinalOutput != in || deltas.String() != in {
				t.Errorf("run %d: %v %v deltas %q", i, res, err, deltas.String())
			}
		}()
	}
	wg.Wait()
}

func TestStreamEquivalenceAbortPolicyBatch(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)))
	script := func() []faketest.Stream {
		return []faketest.Stream{faketest.CallsStream(call("x", "t", `{}`), call("y", "t", `{}`), call("z", "t", `{}`)), faketest.TextStream("ok")}
	}
	plain := faketest.NewStreaming(script()...)
	if _, err := mustRunner(t, WithProvider(plain)).Run(context.Background(), a, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	streamed := faketest.NewStreaming(script()...)
	s := mustStream(t, mustRunner(t, WithProvider(streamed)), a, "go")
	collect(s)
	if _, err := s.Result(); err != nil {
		t.Fatal(err)
	}
	p, q := plain.Requests(), streamed.Requests()
	if !reflect.DeepEqual(p, q) || kinds(q[1].Items) != "u:go c:x c:y c:z r:x r:y r:z" {
		t.Fatalf("history differs: %s vs %s", kinds(p[1].Items), kinds(q[1].Items))
	}
}

func TestStreamCancelledBeforeIteration(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	f := faketest.NewStreaming(faketest.TextStream("x"), faketest.TextStream("y"))
	r := mustRunner(t, WithProvider(f))
	a := mustAgent(t, "A", agent.WithModel("m"))
	plain, _ := r.RunStreamed(ctx, a, items.UserMessage("q"))
	withSession, _ := r.RunStreamed(ctx, a, items.UserMessage("q"), WithSession(session.NewMemory()))
	for name, s := range map[string]*RunStream{"plain": plain, "session": withSession} {
		assertOrder(t, collect(s), "finished:error")
		if _, err := s.Result(); !errors.Is(err, context.Canceled) {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
	if g, st, _ := f.Counts(); g+st != 0 {
		t.Fatal("provider called with a cancelled context")
	}
}

func TestStreamCancelInFinalItemBody(t *testing.T) {
	for _, withSession := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		f := faketest.NewStreaming(faketest.TextStream("x"))
		r := mustRunner(t, WithProvider(f))
		a := mustAgent(t, "A", agent.WithModel("m"))
		sess := session.NewMemory()
		var s *RunStream
		if withSession {
			s, _ = r.RunStreamed(ctx, a, items.UserMessage("q"), WithSession(sess))
		} else {
			s, _ = r.RunStreamed(ctx, a, items.UserMessage("q"))
		}
		var last StreamEvent
		for ev := range s.Events() {
			if e, ok := ev.(ItemEvent); ok && e.Name == ItemEventMessageOutput {
				cancel()
			}
			last = ev
		}
		fin := last.(RunFinishedEvent)
		if fin.Result != nil || !errors.Is(fin.Err, context.Canceled) {
			t.Fatalf("session=%v: finished = %+v", withSession, fin)
		}
		if h := loadAll(t, sess); len(h.Items) != 0 {
			t.Fatalf("session=%v: items persisted after cancellation", withSession)
		}
		cancel()
	}
}
