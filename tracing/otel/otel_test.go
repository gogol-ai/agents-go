package otel_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
	"github.com/gogol-ai/agents-go/tracing"
	tracingotel "github.com/gogol-ai/agents-go/tracing/otel"
)

func newProvider() (*sdktrace.TracerProvider, *tracetest.InMemoryExporter) {
	exp := tracetest.NewInMemoryExporter()
	return sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp)), exp
}

func attrMap(s tracetest.SpanStub) map[string]attribute.Value {
	m := map[string]attribute.Value{}
	for _, kv := range s.Attributes {
		m[string(kv.Key)] = kv.Value
	}
	return m
}

func findSpan(t *testing.T, spans tracetest.SpanStubs, name string) tracetest.SpanStub {
	t.Helper()
	for _, s := range spans {
		if s.Name == name {
			return s
		}
	}
	t.Fatalf("no span named %q among %d spans", name, len(spans))
	return tracetest.SpanStub{}
}

func TestNewRejectsNilProvider(t *testing.T) {
	var typedNil *sdktrace.TracerProvider
	for name, p := range map[string]trace.TracerProvider{"nil": nil, "typed nil": typedNil} {
		tr, err := tracingotel.New(p)
		if !errors.Is(err, tracingotel.ErrInvalidConfig) || tr != nil {
			t.Errorf("%s: New = %v, %v; want ErrInvalidConfig and no tracer", name, tr, err)
		}
	}
	p, _ := newProvider()
	if tr, err := tracingotel.New(p); err != nil || tr == nil {
		t.Fatalf("New = %v, %v", tr, err)
	}
}

type stringer struct{}

func (stringer) MarshalJSON() ([]byte, error) { return nil, errors.New("no json") }
func (stringer) String() string               { return "stringer!" }

type panicky struct{}

func (panicky) MarshalJSON() ([]byte, error) { panic("boom") }

type name string

func TestAttributeConversion(t *testing.T) {
	p, exp := newProvider()
	tr, err := tracingotel.New(p)
	if err != nil {
		t.Fatal(err)
	}
	_, trc := tracing.Start(context.Background(), tr, "wf", tracing.WithAttributes(
		tracing.Attr("s", "x"), tracing.Attr("named", name("n")), tracing.Attr("b", true),
		tracing.Attr("i", 7), tracing.Attr("i8", int8(-3)), tracing.Attr("u", uint8(9)),
		tracing.Attr("big", uint64(math.MaxUint64)), tracing.Attr("edge", uint64(math.MaxInt64)),
		tracing.Attr("f32", float32(1.5)), tracing.Attr("dur", 2*time.Second),
		tracing.Attr("strs", []string{"a", "b"}), tracing.Attr("ints", []int{1, 2}),
		tracing.Attr("bools", []bool{true}), tracing.Attr("floats", [2]float64{1, 2}),
		tracing.Attr("map", map[string]int{"a": 1}), tracing.Attr("mixed", []any{1, "a"}),
		tracing.Attr("nil", nil), tracing.Attr("stringer", stringer{}), tracing.Attr("panicky", panicky{}),
	))
	trc.End(nil)

	spans := exp.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("got %d spans, want 1", len(spans))
	}
	got := attrMap(spans[0])
	check := func(key string, want attribute.Value) {
		t.Helper()
		v, ok := got[key]
		if !ok || v.Type() != want.Type() || !reflect.DeepEqual(v.AsInterface(), want.AsInterface()) {
			t.Errorf("%s = %v (%v), want %v (%v)", key, v.String(), v.Type(), want.String(), want.Type())
		}
	}
	check("s", attribute.StringValue("x"))
	check("named", attribute.StringValue("n"))
	check("b", attribute.BoolValue(true))
	check("i", attribute.Int64Value(7))
	check("i8", attribute.Int64Value(-3))
	check("u", attribute.Int64Value(9))
	check("edge", attribute.Int64Value(math.MaxInt64))
	check("big", attribute.StringValue("18446744073709551615"))
	check("f32", attribute.Float64Value(1.5))
	check("dur", attribute.Int64Value(int64(2*time.Second)))
	check("strs", attribute.StringSliceValue([]string{"a", "b"}))
	check("ints", attribute.Int64SliceValue([]int64{1, 2}))
	check("bools", attribute.BoolSliceValue([]bool{true}))
	check("floats", attribute.Float64SliceValue([]float64{1, 2}))
	check("map", attribute.StringValue(`{"a":1}`))
	check("mixed", attribute.StringValue(`[1,"a"]`))
	check("nil", attribute.StringValue("null"))
	check("stringer", attribute.StringValue("stringer!"))
	if v := got["panicky"]; v.Type() != attribute.STRING {
		t.Errorf("panicky = %v, want a string", v.String())
	}
	check(tracingotel.KindAttribute, attribute.StringValue("trace"))
}

type secretError struct{ arg string }

func (e *secretError) Error() string { return "bad argument " + e.arg }

func TestErrorTypes(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	cases := []struct {
		err  error
		want string
	}{
		{context.Canceled, "context.Canceled"},
		{fmt.Errorf("run: %w", context.DeadlineExceeded), "context.DeadlineExceeded"},
		{errors.New("plain"), "*errors.errorString"},
		{errors.Join(&secretError{"x"}, errors.New("y")), "*otel_test.secretError"},
		{fmt.Errorf("a: %w", fmt.Errorf("b: %w", &secretError{"x"})), "*otel_test.secretError"},
		{fmt.Errorf("two: %w and %w", &secretError{"x"}, errors.New("y")), "*otel_test.secretError"},
	}
	for i, c := range cases {
		tr.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: fmt.Sprint("s", i)}).End(c.err)
	}
	spans := exp.GetSpans()
	for i, c := range cases {
		if got := findSpan(t, spans, fmt.Sprint("s", i)).Status.Description; got != c.want {
			t.Errorf("case %d: status description %q, want %q", i, got, c.want)
		}
	}
}

func TestErrorStatus(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	ctx := context.Background()
	s := tr.StartSpan(ctx, nil, tracing.SpanInfo{Kind: tracing.KindTool, Name: "bad"})
	s.SetAttributes(tracing.Attr("late", 1))
	s.End(fmt.Errorf("tool failed: %w", &secretError{"top-secret-arg"}))
	ok := tr.StartSpan(ctx, nil, tracing.SpanInfo{Kind: tracing.KindTool, Name: "good"})
	ok.End(nil)

	spans := exp.GetSpans()
	bad, good := findSpan(t, spans, "bad"), findSpan(t, spans, "good")
	const wantType = "*otel_test.secretError"
	if bad.Status.Code != codes.Error || bad.Status.Description != wantType {
		t.Errorf("bad status = %+v, want description %q", bad.Status, wantType)
	}
	if len(bad.Events) != 1 || bad.Events[0].Name != "exception" ||
		len(bad.Events[0].Attributes) != 1 || bad.Events[0].Attributes[0].Value.AsString() != wantType {
		t.Errorf("bad events = %+v, want one exception event carrying only the type", bad.Events)
	}
	for _, e := range bad.Events {
		for _, kv := range e.Attributes {
			if strings.Contains(kv.Value.String(), "top-secret-arg") {
				t.Errorf("event attribute %s leaks the error message", kv.Key)
			}
		}
	}
	if _, found := attrMap(bad)["late"]; !found {
		t.Error("attribute set after start is missing")
	}
	if good.Status.Code != codes.Unset || len(good.Events) != 0 {
		t.Errorf("good status = %+v events = %v", good.Status, good.Events)
	}
	if bad.SpanKind != trace.SpanKindInternal {
		t.Errorf("span kind = %v, want internal", bad.SpanKind)
	}
}

// scripted replies per model name, in order.
type scripted struct {
	mu    sync.Mutex
	steps map[string][]model.Response
}

func (p *scripted) Generate(_ context.Context, req model.Request) (model.Response, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	q := p.steps[req.Model]
	if len(q) == 0 {
		return model.Response{}, errors.New("exhausted")
	}
	p.steps[req.Model] = q[1:]
	return q[0], nil
}

func text(s string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &s}}}
}

func call(id, name, args string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}}}}
}

// runTraced runs a workflow with a tool, a nested AgentTool, and a handoff,
// traced into exp through ctx.
func runTraced(t *testing.T, ctx context.Context, p *sdktrace.TracerProvider, sensitive bool) {
	t.Helper()
	echo, err := tool.FunctionOf("echo", "echo", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "secret-result", nil })
	if err != nil {
		t.Fatal(err)
	}
	inner, _ := agent.New("inner", agent.WithModel("m-inner"), agent.WithTools(echo))
	innerTool, err := agent.NewAgentTool(inner, agent.WithAgentToolName("ask_inner"))
	if err != nil {
		t.Fatal(err)
	}
	other, _ := agent.New("other", agent.WithModel("m-other"))
	root, err := agent.New("root", agent.WithModel("m-root"),
		agent.WithAgentTools(innerTool), agent.WithHandoffs(agent.HandoffTo(other)))
	if err != nil {
		t.Fatal(err)
	}
	prov := &scripted{steps: map[string][]model.Response{
		"m-root":  {call("c1", "ask_inner", `{"input":"hi"}`), call("c2", "transfer_to_other", `{}`)},
		"m-inner": {call("c3", "echo", `{"q":"secret-arg"}`), text("inner done")},
		"m-other": {text("final")},
	}}
	r, err := runner.New(runner.WithProvider(prov), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		t.Fatal(err)
	}
	tr, err := tracingotel.New(p)
	if err != nil {
		t.Fatal(err)
	}
	ctx, trc := tracing.Start(ctx, tr, "wf", tracing.WithSensitiveData(sensitive))
	if _, err := r.Run(ctx, root, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	trc.End(nil)
}

func parentOf(t *testing.T, spans tracetest.SpanStubs, s tracetest.SpanStub) string {
	t.Helper()
	if !s.Parent.IsValid() {
		return ""
	}
	for _, o := range spans {
		if o.SpanContext.SpanID() == s.Parent.SpanID() {
			return o.Name
		}
	}
	t.Fatalf("parent of %q is not an exported span", s.Name)
	return ""
}

func TestRunSpanTree(t *testing.T) {
	p, exp := newProvider()
	runTraced(t, context.Background(), p, false)
	spans := exp.GetSpans()

	want := map[string]string{ // span -> parent span
		"wf":                    "",
		"root":                  "wf",
		"ask_inner":             "root",
		"inner":                 "ask_inner",
		"echo":                  "inner",
		"handoff root -> other": "wf",
		"other":                 "wf",
	}
	for name, parent := range want {
		s := findSpan(t, spans, name)
		if got := parentOf(t, spans, s); got != parent {
			t.Errorf("parent of %q = %q, want %q", name, got, parent)
		}
		if s.SpanContext.TraceID() != spans[0].SpanContext.TraceID() {
			t.Errorf("span %q is in another trace", name)
		}
		if !s.EndTime.After(time.Time{}) {
			t.Errorf("span %q not ended", name)
		}
	}
	if k := attrMap(findSpan(t, spans, "echo"))[tracingotel.KindAttribute]; k.AsString() != "tool" {
		t.Errorf("echo kind = %q, want tool", k.AsString())
	}
	var llm int
	for _, s := range spans {
		if attrMap(s)[tracingotel.KindAttribute].AsString() == "llm" {
			llm++
		}
	}
	if llm != 5 {
		t.Errorf("got %d llm spans, want 5 (root x2, inner x2, other x1)", llm)
	}
}

func TestJoinsExistingTrace(t *testing.T) {
	p, exp := newProvider()
	ctx, outer := p.Tracer("test").Start(context.Background(), "incoming")
	runTraced(t, ctx, p, false)
	outer.End()
	spans := exp.GetSpans()
	wf := findSpan(t, spans, "wf")
	if got := parentOf(t, spans, wf); got != "incoming" {
		t.Errorf("parent of wf = %q, want incoming", got)
	}
	for _, s := range spans {
		if s.SpanContext.TraceID() != outer.SpanContext().TraceID() {
			t.Errorf("span %q is not in the incoming trace", s.Name)
		}
	}
}

func TestStandaloneStartsNewTrace(t *testing.T) {
	p, exp := newProvider()
	runTraced(t, context.Background(), p, false)
	if wf := findSpan(t, exp.GetSpans(), "wf"); wf.Parent.IsValid() {
		t.Errorf("standalone root has parent %v", wf.Parent)
	}
}

func TestSensitiveData(t *testing.T) {
	has := func(spans tracetest.SpanStubs, key string) bool {
		for _, s := range spans {
			if _, ok := attrMap(s)[key]; ok {
				return true
			}
		}
		return false
	}
	p, exp := newProvider()
	runTraced(t, context.Background(), p, false)
	for _, key := range []string{"tool.arguments", "tool.output", "agent.output", "llm.instructions"} {
		if has(exp.GetSpans(), key) {
			t.Errorf("%s exported without sensitive data", key)
		}
	}
	p2, exp2 := newProvider()
	runTraced(t, context.Background(), p2, true)
	for _, key := range []string{"tool.arguments", "tool.output", "agent.output"} {
		if !has(exp2.GetSpans(), key) {
			t.Errorf("%s missing with sensitive data", key)
		}
	}
}

func TestNoGoroutinesLeft(t *testing.T) {
	p, _ := newProvider() // a syncing exporter starts no goroutines of its own
	before := runtime.NumGoroutine()
	runTraced(t, context.Background(), p, false)
	deadline := time.Now().Add(time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before {
		t.Errorf("goroutines: %d before, %d after", before, after)
	}
}

func TestExplicitSpanTimes(t *testing.T) {
	p, exp := newProvider()
	tr, err := tracingotel.New(p)
	if err != nil {
		t.Fatal(err)
	}
	slow, _ := guardrail.NewInput("slow", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		time.Sleep(50 * time.Millisecond)
		return guardrail.Result{}, nil
	})
	var started time.Time
	hk := tracing.Hooks()
	inner := hk.OnGuardrail
	hk.OnGuardrail = func(ctx context.Context, info hooks.GuardrailInfo) error {
		started = info.Started
		return inner(ctx, info)
	}
	a, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(slow))
	text := "ok"
	r, _ := runner.New(runner.WithRunHooks(hk), runner.WithProvider(providerFunc(func(context.Context, model.Request) (model.Response, error) {
		return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
	})))
	ctx, trace := tracing.Start(context.Background(), tr, "wf")
	_, err = r.Run(ctx, a, items.UserMessage("hi"))
	trace.End(err)
	if err != nil {
		t.Fatal(err)
	}
	g := findSpan(t, exp.GetSpans(), "slow")
	if !g.StartTime.Equal(started) || g.EndTime.Sub(g.StartTime) < 50*time.Millisecond {
		t.Fatalf("span %v..%v, guardrail started %v", g.StartTime, g.EndTime, started)
	}
	if attrMap(g)[tracingotel.KindAttribute].AsString() != string(tracing.KindGuardrail) {
		t.Fatalf("kind = %v", attrMap(g)[tracingotel.KindAttribute])
	}
}

type providerFunc func(context.Context, model.Request) (model.Response, error)

func (f providerFunc) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	return f(ctx, req)
}
