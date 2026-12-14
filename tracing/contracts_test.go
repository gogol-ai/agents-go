package tracing_test

import (
	"context"
	"errors"
	"fmt"
	"github.com/gogol-ai/agents-go/hooks"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tracing"
)

// countingTracer counts what a Trace does to its spans.
type countingTracer struct {
	started, ended atomic.Int64
	lastErr        atomic.Value // error
	attrs          [][]tracing.Attribute
	mu             sync.Mutex
}

type countingSpan struct{ t *countingTracer }

func (t *countingTracer) StartSpan(_ context.Context, _ tracing.Span, info tracing.SpanInfo) tracing.Span {
	t.started.Add(1)
	t.mu.Lock()
	t.attrs = append(t.attrs, info.Attributes)
	t.mu.Unlock()
	return &countingSpan{t}
}
func (s *countingSpan) SetAttributes(...tracing.Attribute) {}
func (s *countingSpan) End(err error) {
	s.t.ended.Add(1)
	if err != nil {
		s.t.lastErr.Store(err)
	}
}

func TestStartNilTracerIsANoOp(t *testing.T) {
	ctx := context.Background()
	got, tr := tracing.Start(ctx, nil, "wf", tracing.WithAttributes(tracing.Attr("k", "v")))
	if got != ctx {
		t.Error("a nil tracer must return ctx unchanged")
	}
	if tracing.FromContext(got) != nil {
		t.Error("a nil tracer must not put a trace in the context")
	}
	if tr == nil {
		t.Fatal("Start must return a usable Trace even without a tracer")
	}
	tr.End(errors.New("x")) // must not panic
	tr.End(nil)
}

func TestFromContextWithoutTrace(t *testing.T) {
	if tracing.FromContext(context.Background()) != nil {
		t.Error("FromContext of a plain context must be nil")
	}
}

func TestTraceEndIsIdempotentAndConcurrent(t *testing.T) {
	ct := &countingTracer{}
	_, tr := tracing.Start(context.Background(), ct, "wf")
	first := errors.New("first")
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if i == 0 {
				tr.End(first)
			} else {
				tr.End(nil)
			}
		}()
	}
	wg.Wait()
	tr.End(errors.New("late"))
	if n := ct.ended.Load(); n != 1 {
		t.Errorf("the root span was ended %d times, want exactly 1", n)
	}
	if n := ct.started.Load(); n != 1 {
		t.Errorf("%d spans started, want 1", n)
	}
}

func TestEndErrorReachesOpenSpans(t *testing.T) {
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	h := tracing.Hooks()
	info := runinfo.ExecutionInfo{Agent: runinfo.AgentInfo{Name: "a"}}
	if err := h.OnAgentStart(ctx, hooks.AgentStartInfo{ExecutionInfo: info}); err != nil {
		t.Fatal(err)
	}
	boom := errors.New("boom")
	tr.End(boom)
	for _, s := range rec.Spans() {
		if !s.Ended || !errors.Is(s.Err, boom) {
			t.Errorf("span %q: ended=%v err=%v, want ended with boom", s.Name, s.Ended, s.Err)
		}
	}
	// After End the hooks record nothing.
	n := len(rec.Spans())
	_ = h.OnAgentStart(ctx, hooks.AgentStartInfo{ExecutionInfo: info})
	if got := len(rec.Spans()); got != n {
		t.Errorf("a hook after End started a span (%d -> %d)", n, got)
	}
}

func TestWithAttributesIsCopied(t *testing.T) {
	ct := &countingTracer{}
	attrs := []tracing.Attribute{tracing.Attr("a", 1)}
	opt := tracing.WithAttributes(attrs...)
	attrs[0] = tracing.Attr("changed", 2)
	_, tr := tracing.Start(context.Background(), ct, "wf", opt)
	defer tr.End(nil)
	if len(ct.attrs) != 1 || len(ct.attrs[0]) != 1 || ct.attrs[0][0].Key != "a" {
		t.Errorf("root attributes = %v, want the attribute as it was given", ct.attrs)
	}
}

func TestZeroRecorderIsUsable(t *testing.T) {
	var rec tracing.Recorder
	ctx, tr := tracing.Start(context.Background(), &rec, "wf")
	_ = ctx
	tr.End(nil)
	spans := rec.Spans()
	if len(spans) != 1 || !spans[0].Ended || spans[0].Kind != tracing.KindTrace || spans[0].Parent != nil {
		t.Fatalf("zero Recorder recorded %+v", spans)
	}
}

func TestRecorderCopiesAttributeSlices(t *testing.T) {
	rec := tracing.NewRecorder()
	attrs := []tracing.Attribute{tracing.Attr("a", "1")}
	s := rec.StartSpan(context.Background(), nil, tracing.SpanInfo{Kind: tracing.KindTool, Name: "x", Attributes: attrs})
	attrs[0] = tracing.Attr("a", "changed")
	set := []tracing.Attribute{tracing.Attr("b", "2")}
	s.SetAttributes(set...)
	set[0] = tracing.Attr("b", "changed")
	s.End(nil)
	got := rec.Spans()[0].Attributes
	if got["a"] != "1" || got["b"] != "2" || len(got) != 2 {
		t.Errorf("attributes = %v; the caller's slices must not be retained", got)
	}
}

func TestRecorderSpansReturnsACopy(t *testing.T) {
	rec := tracing.NewRecorder()
	rec.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "a"})
	list := rec.Spans()
	list[0] = nil
	if rec.Spans()[0] == nil {
		t.Error("modifying the slice from Spans changed the Recorder")
	}
	rec.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "b"})
	if len(list) != 1 {
		t.Error("the slice from Spans must not grow with the Recorder")
	}
}

func TestRecorderParentOfForeignSpan(t *testing.T) {
	rec := tracing.NewRecorder()
	other := tracing.NewRecorder()
	foreign := other.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "p"})
	s := rec.StartSpan(context.Background(), foreign, tracing.SpanInfo{Name: "c"})
	s.End(nil)
	// A *RecordedSpan of another Recorder is still linked: documented as
	// "a *RecordedSpan of any Recorder".
	if rec.Spans()[0].Parent == nil {
		t.Error("a RecordedSpan parent must be linked")
	}
	s2 := rec.StartSpan(context.Background(), &countingSpan{}, tracing.SpanInfo{Name: "d"})
	s2.End(nil)
	if rec.Spans()[1].Parent != nil {
		t.Error("a parent that is not a RecordedSpan must give no Parent")
	}
}

func TestRecorderEndTwiceLastWins(t *testing.T) {
	rec := tracing.NewRecorder()
	s := rec.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "a"})
	first, second := errors.New("1"), errors.New("2")
	s.End(first)
	s.End(second)
	if got := rec.Spans()[0].Err; !errors.Is(got, second) {
		t.Errorf("Err = %v, want the last End's", got)
	}
}

// TestConcurrentTraceUse drives one Trace from several goroutines, as the
// hooks of concurrent tool calls do, while a Recorder is read.
func TestConcurrentTraceUse(t *testing.T) {
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	h := tracing.Hooks()
	exec := runinfo.ExecutionInfo{Agent: runinfo.AgentInfo{Name: "a"}}
	if err := h.OnAgentStart(ctx, hooks.AgentStartInfo{ExecutionInfo: exec}); err != nil {
		t.Fatal(err)
	}
	const workers = 16
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id := fmt.Sprintf("call-%d", i)
			call := items.FunctionCall{ID: id, Name: "t"}
			_ = h.OnToolStart(ctx, hooks.ToolStartInfo{ExecutionInfo: exec, Call: call})
			_ = rec.Spans() // concurrent readers
			_ = h.OnToolEnd(ctx, hooks.ToolEndInfo{ExecutionInfo: exec, Call: call, Result: items.FunctionResult{CallID: id, Output: "ok"}})
		}()
	}
	wg.Wait()
	tr.End(nil)
	spans := rec.Spans()
	if len(spans) != 2+workers { // root, agent, tools
		t.Fatalf("%d spans, want %d", len(spans), 2+workers)
	}
	for _, s := range spans {
		if !s.Ended {
			t.Errorf("span %q was left open", s.Name)
		}
	}
}
