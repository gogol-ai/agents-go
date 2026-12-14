// Package tracing records the execution of an agents Run as a tree of spans
// and hands them to a [Tracer]. It is built entirely on the core's lifecycle
// [hooks.Hooks]; the core knows nothing about it.
//
// Start a trace around a Run and register [Hooks] on the Runner:
//
//	r, _ := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
//	ctx, trace := tracing.Start(ctx, tracer, "support-workflow")
//	result, err := r.Run(ctx, ag, items.UserMessage("hello"))
//	trace.End(err)
//
// Hooks do nothing for a Run whose context carries no trace, so one Runner
// can serve traced and untraced Runs. The tree is: trace root, then one span
// per Agent activation, below it its model calls, tool calls, handoffs, and
// guardrails; an AgentTool call's span is the parent of the nested
// execution's spans.
//
// Guardrail spans ([KindGuardrail]) come from [hooks.Hooks.OnGuardrail],
// which reports each evaluated guardrail after the fact, so they carry an
// explicit start time ([SpanInfo.Start]) and are ended at the evaluation's
// end through [TimedSpan] when the span supports it. A tool output
// guardrail's span is a child of its tool call's span; blocking input
// guardrails, which run before the Agent's span exists, hang under the span
// the Agent's will hang under. A tripped tripwire is the
// [AttrGuardrailTriggered] attribute; a failing guardrail ends its span with
// its error. The attribute keys the hooks set are exported as constants
// (AttrToolName, AttrLLMModel, ...) for adapters.
//
// [Tracer] and [Span] are small and provider-neutral so that an adapter for
// OpenTelemetry or any other backend can live in its own module and add
// no dependency here. [Recorder] is an in-memory Tracer for tests.
//
// Tool arguments and results and model input and output are sensitive and are
// attached only with [WithSensitiveData]. A tool call that ended in an error
// result ends its span with an error. A nested execution that failed into
// such a result has the spans it left open ended, with that error, when its
// AgentTool call ends; any other span whose hook never fired its end (a
// failed Run) is ended by [Trace.End] with the error given to End.
//
// In a concurrent tool batch (runner.WithToolConcurrency) tool spans start
// when calls are scheduled and end after the whole batch finished, so their
// durations are not per-call timings.
//
// One trace may cover several Runs; see [Trace] for how they are told apart
// and why their errors are not.
//
// # Contracts
//
// The package starts no goroutines and holds no resources of its own: the
// application creates and flushes its [Tracer] (and any exporter behind it)
// and ends every [Trace] it starts; nothing here closes a Tracer. [Hooks]
// are immutable and may be shared by any number of Runners and Runs; all
// per-Run state lives in the [Trace] carried by the Run's context. A [Trace]
// is concurrent-safe, a [Recorder] is concurrent-safe, and the safety of a
// trace's spans beyond that depends on the [Tracer] in use. Values handed to
// a Tracer (attribute values, the [SpanInfo.Attributes] slice) are owned by
// the tracing package for the duration of the call only; see [Tracer] and
// [Attribute].
package tracing

import (
	"cmp"
	"context"
	"maps"
	"slices"
	"sync"
	"time"

	"github.com/gogol-ai/agents-go/runinfo"
)

// SpanKind classifies a span.
type SpanKind string

// Span kinds.
const (
	KindTrace   SpanKind = "trace"
	KindAgent   SpanKind = "agent"
	KindLLM     SpanKind = "llm"
	KindTool    SpanKind = "tool"
	KindHandoff SpanKind = "handoff"
	// KindGuardrail is one guardrail evaluation.
	KindGuardrail SpanKind = "guardrail"
)

// Attribute keys set by [Hooks]. Adapters should use these constants
// rather than spelling the keys; their values are stable.
const (
	// AttrGroupID, given to [Start] with [WithAttributes], groups related
	// traces, for example the turns of one conversation. Backends with a
	// group concept use it as the group.
	AttrGroupID = "trace.group_id"

	AttrAgentName   = "agent.name"
	AttrAgentDepth  = "agent.depth"
	AttrAgentOutput = "agent.output"

	AttrLLMModel        = "llm.model"
	AttrLLMTools        = "llm.tools"
	AttrLLMInstructions = "llm.instructions"

	AttrUsageInputTokens  = "usage.input_tokens"
	AttrUsageOutputTokens = "usage.output_tokens"
	AttrUsageTotalTokens  = "usage.total_tokens"

	AttrToolName      = "tool.name"
	AttrToolCallID    = "tool.call_id"
	AttrToolType      = "tool.type"
	AttrToolArguments = "tool.arguments"
	AttrToolOutput    = "tool.output"
	AttrToolIsError   = "tool.is_error"

	AttrHandoffFrom = "handoff.from"
	AttrHandoffTo   = "handoff.to"

	AttrGuardrailName      = "guardrail.name"
	AttrGuardrailKind      = "guardrail.kind"
	AttrGuardrailRunLevel  = "guardrail.run_level"
	AttrGuardrailParallel  = "guardrail.parallel"
	AttrGuardrailTriggered = "guardrail.triggered"
	AttrGuardrailRejected  = "guardrail.rejected"
)

// Attribute is one key/value pair on a span.
//
// Value is stored and passed on as it is: it is not copied, so a pointer,
// slice, map or other reference value inside it stays shared with whoever
// created it. Whoever sets an Attribute must not modify such a
// value afterwards, and a [Tracer] that keeps one beyond the call must copy
// it first and must never modify it. The zero Attribute (empty key, nil
// value) is valid. Attribute is a plain value type with no concurrency of
// its own (immutable, apart from what Value refers to).
type Attribute struct {
	Key   string
	Value any
}

// Attr builds an Attribute with key and value. value is not copied and may
// be nil.
func Attr(key string, value any) Attribute { return Attribute{Key: key, Value: value} }

// SpanInfo describes a span about to start. It is a value passed to
// [Tracer.StartSpan]; it is not retained by the tracing package after the
// call.
type SpanInfo struct {
	Kind SpanKind
	Name string
	// Attributes is owned by the caller of StartSpan and valid only during
	// the call: a Tracer must not modify the slice and must copy it (the
	// elements; their Values stay shared, see [Attribute]) to keep it.
	Attributes []Attribute
	// Start is when the span started, for a span recorded after the fact
	// (guardrail spans); zero means now. A Tracer that ignores it uses the
	// time of the call.
	Start time.Time
}

// Tracer creates spans. It is an extension point: implementations must be
// safe for concurrent use (concurrent-safe), because one Trace calls it from
// the goroutines that run tools, guardrails and model calls. A Tracer is
// created and shut down by the application; the tracing package never
// closes it.
//
// StartSpan is called while the [Trace] holds its internal lock, so it must
// return promptly and must not call back into the Trace, [Hooks], or the
// Run. It must not return nil.
type Tracer interface {
	// StartSpan starts a span. parent is the Span a previous StartSpan on
	// the same Tracer returned, or nil for the root. ctx is the context of
	// the operation, for adapters that propagate a native span context; it
	// is not a deadline for the span's life, and the cancellation of ctx
	// does not end a span (the Trace does, through [Span.End]).
	// info is owned by the caller, see [SpanInfo].
	StartSpan(ctx context.Context, parent Span, info SpanInfo) Span
}

// Span is one started span. The Trace calls SetAttributes any number of times
// before End, and End exactly once (or EndAt for a [TimedSpan], instead of
// End). The Trace serializes the calls on one Span, so a Span need not be
// safe for concurrent use, but consecutive calls may come from different
// goroutines: a Span must not assume goroutine affinity.
type Span interface {
	// SetAttributes adds or replaces attributes. attrs is owned by the
	// caller and valid only during the call, see [SpanInfo.Attributes].
	SetAttributes(attrs ...Attribute)
	// End finishes the span. err is the failure that ended it, or nil.
	End(err error)
}

// TimedSpan is a [Span] that can also be ended at a given time. The Trace
// uses EndAt, when a span implements it, for spans recorded after the fact;
// otherwise it calls End, and the span ends at the time of the call.
type TimedSpan interface {
	Span
	EndAt(err error, at time.Time)
}

// endAt ends s at the given time when it supports that.
func endAt(s Span, err error, at time.Time) {
	if ts, ok := s.(TimedSpan); ok {
		ts.EndAt(err, at)
		return
	}
	s.End(err)
}

// Option configures [Start] and [Hooks].
type Option func(*config)

type config struct {
	sensitive bool
	attrs     []Attribute
}

// WithSensitiveData also records tool arguments and results, model
// instructions and final text. Off by default. Options are applied in order
// and a later option overrides an earlier one; a nil Option panics.
func WithSensitiveData(on bool) Option { return func(c *config) { c.sensitive = on } }

// WithAttributes adds attributes to the trace's root span (workflow
// metadata, a group or conversation ID, ...). Only meaningful for [Start].
// The attributes accumulate over repeated options; the slice passed in is
// copied when the option is created (the Values are not, see [Attribute]).
func WithAttributes(attrs ...Attribute) Option {
	attrs = slices.Clone(attrs) // the option may be applied after the caller reuses its slice
	return func(c *config) { c.attrs = append(c.attrs, attrs...) }
}

// Trace is one traced workflow. It is single-use: it is created by [Start],
// covers one workflow, and cannot be restarted after [Trace.End]. It is
// concurrent-safe: the hooks of concurrent tool calls, guardrails and nested
// executions may use it at once; this relies on its [Tracer] being
// concurrent-safe. The zero Trace is not usable (use [Start]); a nil *Trace
// is not usable either, its methods panic. A Trace holds no resource other
// than the spans its Tracer created; the caller releases them by calling
// [Trace.End].
//
// # Several Runs under one Trace
//
// A Trace may cover several Runs: sequential, concurrent, or started by a
// tool handler with the traced context. The hooks tell them apart by
// [runinfo.RunID] and [runinfo.ExecutionID], so each Run's spans keep their own
// parents and are ended by that Run's hooks. Each Run's first activation is
// a child of the root span. A resumed Run keeps its Run ID and continues its
// open spans under the same Trace; under a new Trace its calls hang under
// the root. Two Runs resuming copies of one paused state at once share a Run
// ID and are not told apart.
//
// Errors are per Trace, not per Run: hooks never see a Run fail, so the
// spans a failed Run left open are ended only by [Trace.End], with End's
// error, and End also ends every other Run's open spans and stops recording.
// Call End once every Run under the Trace has returned; a Run whose failure
// should show on its own spans (a Run a handler starts and whose error the
// handler absorbs, say) needs its own Trace.
//
// Spans are tracked by the Trace's own identifiers, never by comparing
// [Span] values, so any Span type works.
type Trace struct {
	tracer    Tracer
	sensitive bool
	root      Span

	mu    sync.Mutex
	ended bool
	// agents is the open agent span per execution; llms the open model-call
	// span per execution; tools the open tool span per execution and call
	// ID.
	agents map[execKey]*entry
	llms   map[execKey]*entry
	tools  map[toolKey]*entry
	// open holds every open span by its sequence number, for End and
	// closeUnder; seq is the last number given.
	open map[uint64]*entry
	seq  uint64
}

// execKey identifies an execution across the Runs of a trace.
type execKey struct {
	run  runinfo.RunID
	exec runinfo.ExecutionID
}

// toolKey identifies a tool call: call IDs are unique within an execution.
type toolKey struct {
	exec execKey
	id   string
}

// entry is a span the Trace started and tracks. Its identity is the entry
// itself and its sequence number, never the Span value.
type entry struct {
	span Span
	// seq orders spans by start, newest highest.
	seq uint64
	// parent is the entry of the span this one hangs under; nil for the
	// root span.
	parent *entry
}

// under reports whether e descends from anc.
func (e *entry) under(anc *entry) bool {
	for p := e.parent; p != nil; p = p.parent {
		if p == anc {
			return true
		}
	}
	return false
}

type ctxKey struct{}

// Start begins a trace named name and returns a context that carries it. The
// caller must call [Trace.End] once the traced work is done. A nil tracer
// (nil interface) is valid: it yields ctx unchanged and a Trace whose
// methods do nothing. ctx must not be nil. Start calls tracer.StartSpan once for
// the root span, with the attributes of [WithAttributes] (the slice is not
// shared with the options). Start does not block and does not watch ctx:
// cancelling ctx neither ends the trace nor its spans.
func Start(ctx context.Context, tracer Tracer, name string, opts ...Option) (context.Context, *Trace) {
	var cfg config
	for _, o := range opts {
		o(&cfg)
	}
	if tracer == nil {
		return ctx, &Trace{ended: true}
	}
	t := &Trace{
		tracer: tracer, sensitive: cfg.sensitive,
		agents: map[execKey]*entry{}, llms: map[execKey]*entry{}, tools: map[toolKey]*entry{},
		open: map[uint64]*entry{},
	}
	t.root = tracer.StartSpan(ctx, nil, SpanInfo{Kind: KindTrace, Name: name, Attributes: cfg.attrs})
	return context.WithValue(ctx, ctxKey{}, t), t
}

// FromContext returns the trace carried by ctx, or nil when there is none.
// Calling a method on the nil result panics; test it first.
func FromContext(ctx context.Context) *Trace {
	t, _ := ctx.Value(ctxKey{}).(*Trace)
	return t
}

// End ends every span still open, newest first, then the root, with err (nil
// for success): the spans of every Run under the trace, whichever Run left
// them open. It is idempotent and safe to call from any goroutine: the
// first call ends the spans, later calls do nothing and their err is
// ignored. After End the hooks of the trace's Runs no longer record
// anything. The spans are ended through the [Tracer]'s spans; End does not
// flush or shut down the Tracer.
func (t *Trace) End(err error) {
	t.mu.Lock()
	if t.ended {
		t.mu.Unlock()
		return
	}
	t.ended = true
	open := newestFirst(t.open, func(*entry) bool { return true })
	t.open, t.agents, t.llms, t.tools = nil, nil, nil, nil
	t.mu.Unlock()
	for _, e := range open {
		e.span.End(err)
	}
	t.root.End(err)
}

// spanOf is the Span of e, or the root span for nil.
func (t *Trace) spanOf(e *entry) Span {
	if e == nil {
		return t.root
	}
	return e.span
}

// start opens a span under parent (nil means the root) and tracks it as open.
func (t *Trace) start(ctx context.Context, parent *entry, info SpanInfo) *entry {
	t.seq++
	e := &entry{span: t.tracer.StartSpan(ctx, t.spanOf(parent), info), seq: t.seq, parent: parent}
	t.open[e.seq] = e
	return e
}

// finish ends e's span and stops tracking it. It does nothing for an entry
// already finished.
func (t *Trace) finish(e *entry, err error, attrs ...Attribute) {
	if !t.isOpen(e) {
		return
	}
	if len(attrs) > 0 {
		e.span.SetAttributes(attrs...)
	}
	e.span.End(err)
	delete(t.open, e.seq)
}

// isOpen reports whether e is tracked as open.
func (t *Trace) isOpen(e *entry) bool { return t.open[e.seq] == e }

// closeUnder ends, newest first and with err, the open spans that descend
// from anc: what a nested execution that failed left behind, since its
// Agent and model-call end hooks never fired. Spans of other Runs and of
// sibling executions never descend from anc. It then forgets the ended
// spans' keys.
func (t *Trace) closeUnder(anc *entry, err error) {
	for _, e := range newestFirst(t.open, func(e *entry) bool { return e.under(anc) }) {
		t.finish(e, err)
	}
	closed := func(_ execKey, e *entry) bool { return !t.isOpen(e) }
	maps.DeleteFunc(t.agents, closed)
	maps.DeleteFunc(t.llms, closed)
	maps.DeleteFunc(t.tools, func(_ toolKey, e *entry) bool { return !t.isOpen(e) })
}

// newestFirst returns the entries of open that keep accepts, newest first.
func newestFirst(open map[uint64]*entry, keep func(*entry) bool) []*entry {
	var out []*entry
	for _, e := range open {
		if keep(e) {
			out = append(out, e)
		}
	}
	slices.SortFunc(out, func(a, b *entry) int { return cmp.Compare(b.seq, a.seq) })
	return out
}

// Recorder is an in-memory [Tracer] that keeps every span, for tests. It is
// an extension-style test double, not meant for production use: it keeps all
// spans until it is dropped. The zero Recorder is ready to use, like
// [NewRecorder]'s. It is concurrent-safe: StartSpan, Spans and the methods of
// its spans may be used from several goroutines. It must not be copied after
// first use. It holds no resource and needs no Close.
type Recorder struct {
	mu    sync.Mutex
	spans []*RecordedSpan
}

// NewRecorder returns an empty Recorder, equivalent to a new zero Recorder.
func NewRecorder() *Recorder { return &Recorder{} }

// RecordedSpan is a span captured by a [Recorder]. It is created by the
// Recorder only; a RecordedSpan built elsewhere has no Recorder and its
// methods panic. Its methods are concurrent-safe, but the exported fields
// are the Recorder's own memory, shared with the test that reads them: they
// are guarded by a lock the fields cannot take, so read them only when no
// span of the trace can still change, that is after [Trace.End] returned
// (or after the span was ended and the call that ended it is known to have
// happened before the read). Attributes is the span's live map: do not
// modify it, and do not read it while the trace is still running. Err, and
// the values in Attributes, are shared with whoever supplied them. A span
// may be ended more than once; the last End or EndAt wins.
type RecordedSpan struct {
	Kind       SpanKind
	Name       string
	Parent     *RecordedSpan
	Attributes map[string]any
	Err        error
	StartTime  time.Time
	EndTime    time.Time
	Ended      bool

	rec *Recorder
}

// StartSpan implements [Tracer]. The attributes of info are copied into the
// span (the slice is not retained; the Values are shared). A parent that is
// not a *RecordedSpan of any Recorder, including nil, gives the span no
// Parent.
func (r *Recorder) StartSpan(_ context.Context, parent Span, info SpanInfo) Span {
	start := info.Start
	if start.IsZero() {
		start = time.Now()
	}
	s := &RecordedSpan{Kind: info.Kind, Name: info.Name, Attributes: map[string]any{}, StartTime: start, rec: r}
	if p, ok := parent.(*RecordedSpan); ok {
		s.Parent = p
	}
	for _, a := range info.Attributes {
		s.Attributes[a.Key] = a.Value
	}
	r.mu.Lock()
	r.spans = append(r.spans, s)
	r.mu.Unlock()
	return s
}

// SetAttributes implements [Span].
func (s *RecordedSpan) SetAttributes(attrs ...Attribute) {
	s.rec.mu.Lock()
	defer s.rec.mu.Unlock()
	for _, a := range attrs {
		s.Attributes[a.Key] = a.Value
	}
}

// End implements [Span].
func (s *RecordedSpan) End(err error) {
	s.rec.mu.Lock()
	defer s.rec.mu.Unlock()
	s.Err, s.EndTime, s.Ended = err, time.Now(), true
}

// EndAt implements [TimedSpan].
func (s *RecordedSpan) EndAt(err error, at time.Time) {
	s.rec.mu.Lock()
	defer s.rec.mu.Unlock()
	s.Err, s.EndTime, s.Ended = err, at, true
}

// Spans returns the spans started so far, in start order. The returned slice
// is a new copy that the caller owns; the *RecordedSpan pointers in it are
// shared with the Recorder, see [RecordedSpan].
func (r *Recorder) Spans() []*RecordedSpan {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]*RecordedSpan(nil), r.spans...)
}
