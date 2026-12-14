package otel_test

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"go.opentelemetry.io/otel/attribute"

	"github.com/gogol-ai/agents-go/tracing"
	tracingotel "github.com/gogol-ai/agents-go/tracing/otel"
)

// A slice handed over as an attribute value is copied: the caller may reuse
// it right away.
func TestSliceAttributesAreCopied(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	strs := []string{"a", "b"}
	ints := []int{1, 2}
	s := tr.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "s", Attributes: []tracing.Attribute{
		tracing.Attr("strs", strs), tracing.Attr("ints", ints),
	}})
	late := []string{"x"}
	s.SetAttributes(tracing.Attr("late", late))
	strs[0], ints[0], late[0] = "changed", 99, "changed"
	s.End(nil)

	got := attrMap(findSpan(t, exp.GetSpans(), "s"))
	if v := got["strs"].AsStringSlice(); len(v) != 2 || v[0] != "a" {
		t.Errorf("strs = %v, want [a b]", v)
	}
	if v := got["ints"].AsInt64Slice(); len(v) != 2 || v[0] != 1 {
		t.Errorf("ints = %v, want [1 2]", v)
	}
	if v := got["late"].AsStringSlice(); len(v) != 1 || v[0] != "x" {
		t.Errorf("late = %v, want [x]", v)
	}
}

// The infos' attribute slice is not retained.
func TestInfoAttributesNotRetained(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	attrs := []tracing.Attribute{tracing.Attr("k", "v")}
	s := tr.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "s", Attributes: attrs})
	attrs[0] = tracing.Attr("k", "changed")
	s.End(nil)
	if got := attrMap(findSpan(t, exp.GetSpans(), "s"))["k"]; got != attribute.StringValue("v") {
		t.Errorf("k = %v, want v", got.String())
	}
}

func TestSpanAfterEndAndTwice(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	s := tr.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "s"})
	s.End(nil)
	s.SetAttributes(tracing.Attr("late", 1)) // no-op, no panic
	s.End(fmt.Errorf("again"))               // no-op, no panic
	spans := exp.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("%d spans exported, want 1", len(spans))
	}
	if _, ok := attrMap(spans[0])["late"]; ok {
		t.Error("an attribute set after End was recorded")
	}
}

func TestForeignParentAndCancelledContext(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	other := tracing.NewRecorder()
	foreign := other.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: "p"})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	// Neither a foreign parent nor a cancelled context stops the span.
	tr.StartSpan(ctx, foreign, tracing.SpanInfo{Name: "child"}).End(nil)
	spans := exp.GetSpans()
	if len(spans) != 1 || spans[0].Parent.IsValid() {
		t.Fatalf("spans = %d, parent valid = %v; want one root span", len(spans), spans[0].Parent.IsValid())
	}
}

// One Tracer is used from several goroutines, each with its own spans, and
// one Trace is shared by several goroutines ending and starting concurrently.
func TestConcurrentUse(t *testing.T) {
	p, exp := newProvider()
	tr, _ := tracingotel.New(p)
	const workers = 16
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			root := tr.StartSpan(context.Background(), nil, tracing.SpanInfo{Name: fmt.Sprint("root", i)})
			child := tr.StartSpan(context.Background(), root, tracing.SpanInfo{Name: fmt.Sprint("child", i)})
			child.SetAttributes(tracing.Attr("i", i))
			child.End(nil)
			root.End(nil)
		}()
	}
	wg.Wait()
	if n := len(exp.GetSpans()); n != 2*workers {
		t.Errorf("%d spans exported, want %d", n, 2*workers)
	}

	ctx, trace := tracing.Start(context.Background(), tr, "shared")
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = tracing.FromContext(ctx)
			trace.End(nil)
		}()
	}
	wg.Wait()
	if n := len(exp.GetSpans()); n != 2*workers+1 {
		t.Errorf("%d spans exported, want %d (the shared root ended once)", n, 2*workers+1)
	}
}
