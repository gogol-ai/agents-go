// Package otel exports the spans of a traced Run to OpenTelemetry. It adapts
// the [tracing.Tracer] interface to an OpenTelemetry [trace.TracerProvider];
// start a trace with [tracing.Start] and register [tracing.Hooks] as usual:
//
//	tracer, err := otel.New(provider)
//	ctx, tr := tracing.Start(ctx, tracer, "workflow")
//	defer tr.End(nil)
//	result, err := r.Run(ctx, ag, items.UserMessage(input))
//
// Every traced span becomes one OpenTelemetry span with the same name, the
// same attributes, and the same parent; the tracing span kind is exported as
// the attribute "agents.span.kind". A trace started from a context that
// already carries an OpenTelemetry span (an incoming request, for example)
// joins that trace. A span that ends with an error gets an error status and an
// "exception" event, both carrying only the error's type (for a wrapped
// error, the innermost wrapper that is not just a wrapper), never its
// message: messages can quote tool arguments or model output, which stay out
// of the trace unless [tracing.WithSensitiveData] is on.
//
// The adapter reads and sets no global state, starts no goroutines, and
// never flushes, shuts down, or configures the provider: that stays with the
// application. The package is named otel, like the OpenTelemetry root
// package it deliberately does not import; alias one of them if both are
// needed. It is a separate module, so the root module gains no dependency
// on OpenTelemetry.
//
// # Contracts
//
// This package is an extension of the tracing package (extension API: an
// adapter, not an application API; applications use it once, to build the
// [tracing.Tracer] they pass to [tracing.Start]). The Tracer from [New] is
// concurrent-safe as far as the provider's Tracer is, which the OpenTelemetry
// API requires of every implementation; its spans are not safe for
// concurrent use by themselves, and the [tracing.Trace] serializes the calls
// on each. The application owns the provider, and must call
// [tracing.Trace.End] for every trace it starts: spans that are never ended
// are never exported. Attribute values are converted when they are handed
// over: scalars and slices become new OpenTelemetry values (slices are
// copied element by element), anything else is rendered to a string, so
// nothing the caller passes is retained or aliased afterwards. Context
// cancellation does not end or drop spans, and no method blocks on it.
package otel

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"runtime/debug"
	"strconv"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"

	"github.com/gogol-ai/agents-go/tracing"
)

const modulePath = "github.com/gogol-ai/agents-go/tracing/otel"

// KindAttribute is the attribute that carries a span's [tracing.SpanKind].
const KindAttribute = "agents.span.kind"

// ErrInvalidConfig matches, with [errors.Is], the error [New] returns for an
// unusable provider.
var ErrInvalidConfig = errors.New("invalid tracing configuration")

// New returns a [tracing.Tracer] that creates its spans with provider. A nil
// provider, including an interface holding a nil pointer, map, slice, func or
// channel, is an error: New returns a nil Tracer and an error for which
// errors.Is(err, [ErrInvalidConfig]) is true. New does not retain anything
// beyond the provider's Tracer, does not start goroutines, and never closes,
// flushes or shuts the provider down. The returned Tracer is concurrent-safe
// when the provider's Tracer is.
func New(provider trace.TracerProvider) (tracing.Tracer, error) {
	if isNil(provider) {
		return nil, fmt.Errorf("agents: %w: provider must not be nil", ErrInvalidConfig)
	}
	opts := []trace.TracerOption{}
	if v := moduleVersion(); v != "" {
		opts = append(opts, trace.WithInstrumentationVersion(v))
	}
	return &tracer{t: provider.Tracer(modulePath, opts...)}, nil
}

type tracer struct{ t trace.Tracer }

// StartSpan implements [tracing.Tracer]. A parent that was returned by this
// Tracer makes the new span its child; any other parent (nil included) makes
// the span a child of the OpenTelemetry span in ctx, if any, or a root. The
// attributes of info are converted and not retained.
func (t *tracer) StartSpan(ctx context.Context, parent tracing.Span, info tracing.SpanInfo) tracing.Span {
	if p, ok := parent.(*span); ok && p != nil {
		ctx = p.ctx
	}
	attrs := make([]attribute.KeyValue, 0, len(info.Attributes)+1)
	attrs = append(attrs, attribute.String(KindAttribute, string(info.Kind)))
	for _, a := range info.Attributes {
		attrs = append(attrs, keyValue(a))
	}
	opts := []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindInternal), trace.WithAttributes(attrs...)}
	if !info.Start.IsZero() {
		opts = append(opts, trace.WithTimestamp(info.Start))
	}
	ctx, s := t.t.Start(ctx, info.Name, opts...)
	return &span{ctx: ctx, s: s}
}

// span keeps the context that carries its OpenTelemetry span, so children
// can be started under it.
type span struct {
	ctx context.Context
	s   trace.Span
}

// SetAttributes implements [tracing.Span]. attrs is converted and not
// retained; the call is a no-op after the span ended, as in OpenTelemetry.
func (s *span) SetAttributes(attrs ...tracing.Attribute) {
	kvs := make([]attribute.KeyValue, 0, len(attrs))
	for _, a := range attrs {
		kvs = append(kvs, keyValue(a))
	}
	s.s.SetAttributes(kvs...)
}

// End implements [tracing.Span]. A non-nil err is exported by type only.
func (s *span) End(err error) { s.end(err) }

// EndAt implements [tracing.TimedSpan]: the span ends at the given time.
func (s *span) EndAt(err error, at time.Time) { s.end(err, trace.WithTimestamp(at)) }

func (s *span) end(err error, opts ...trace.SpanEndOption) {
	if err != nil {
		typ := errorType(err)
		s.s.AddEvent("exception", trace.WithAttributes(attribute.String("exception.type", typ)))
		s.s.SetStatus(codes.Error, typ)
	}
	s.s.End(opts...)
}

// errorType names the type of err without its message. Cancellation and
// deadline errors, which are all alike by type, are named after their values;
// wrappers that add only a message ([fmt.Errorf] with %w, [errors.Join]) are
// looked through.
func errorType(err error) string {
	switch {
	case errors.Is(err, context.Canceled):
		return "context.Canceled"
	case errors.Is(err, context.DeadlineExceeded):
		return "context.DeadlineExceeded"
	}
	for {
		typ := fmt.Sprintf("%T", err)
		switch typ {
		case "*fmt.wrapError":
			err = err.(interface{ Unwrap() error }).Unwrap()
		case "*fmt.wrapErrors", "*errors.joinError":
			errs := err.(interface{ Unwrap() []error }).Unwrap()
			if len(errs) == 0 {
				return typ
			}
			err = errs[0]
		default:
			return typ
		}
		if err == nil {
			return typ
		}
	}
}

// keyValue converts an attribute without ever failing.
func keyValue(a tracing.Attribute) attribute.KeyValue {
	k := attribute.Key(a.Key)
	switch v := a.Value.(type) {
	case string:
		return k.String(v)
	case bool:
		return k.Bool(v)
	case int:
		return k.Int(v)
	case int64:
		return k.Int64(v)
	case float64:
		return k.Float64(v)
	}
	rv := reflect.ValueOf(a.Value)
	switch rv.Kind() {
	case reflect.String:
		return k.String(rv.String())
	case reflect.Bool:
		return k.Bool(rv.Bool())
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return k.Int64(rv.Int())
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		if u := rv.Uint(); u <= math.MaxInt64 {
			return k.Int64(int64(u))
		}
		return k.String(strconv.FormatUint(rv.Uint(), 10))
	case reflect.Float32, reflect.Float64:
		return k.Float64(rv.Float())
	case reflect.Slice, reflect.Array:
		if kv, ok := sliceValue(k, rv); ok {
			return kv
		}
	}
	return k.String(text(a.Value))
}

// sliceValue converts a slice or array whose elements are all strings,
// booleans, signed integers, or floats to the matching native slice type.
func sliceValue(k attribute.Key, rv reflect.Value) (attribute.KeyValue, bool) {
	n := rv.Len()
	switch rv.Type().Elem().Kind() {
	case reflect.String:
		out := make([]string, n)
		for i := range out {
			out[i] = rv.Index(i).String()
		}
		return k.StringSlice(out), true
	case reflect.Bool:
		out := make([]bool, n)
		for i := range out {
			out[i] = rv.Index(i).Bool()
		}
		return k.BoolSlice(out), true
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		out := make([]int64, n)
		for i := range out {
			out[i] = rv.Index(i).Int()
		}
		return k.Int64Slice(out), true
	case reflect.Float32, reflect.Float64:
		out := make([]float64, n)
		for i := range out {
			out[i] = rv.Index(i).Float()
		}
		return k.Float64Slice(out), true
	}
	return attribute.KeyValue{}, false
}

// text renders any value as JSON, or with %v when it does not marshal.
func text(v any) (s string) {
	defer func() {
		if recover() != nil { // a panicking MarshalJSON or String method
			s = "<unprintable " + reflect.TypeOf(v).String() + ">"
		}
	}()
	if b, err := json.Marshal(v); err == nil {
		return string(b)
	}
	return fmt.Sprint(v)
}

// isNil reports whether v is nil or holds a nil pointer-like value.
func isNil(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice, reflect.Func, reflect.Interface, reflect.Chan:
		return rv.IsNil()
	}
	return false
}

// moduleVersion is the version of this module in the build, or "".
func moduleVersion() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	if bi.Main.Path == modulePath && bi.Main.Version != "(devel)" {
		return bi.Main.Version
	}
	for _, d := range bi.Deps {
		if d.Path == modulePath {
			return d.Version
		}
	}
	return ""
}
