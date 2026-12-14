package faketest

import (
	"context"
	"errors"
	"iter"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/internal/leakcheck"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// Provider is a deterministic, network-free model.Provider for tests.
//
// It either replays a fixed sequence of Response values in call order, or
// delegates to a handler function. It records every request and is safe for
// concurrent use.
type Provider struct {
	handler func(ctx context.Context, req model.Request) (model.Response, error)

	mu        sync.Mutex
	responses []Response
	next      int
	requests  []model.Request
}

// Response is one scripted provider reply.
type Response struct {
	// Response is returned when Err is nil.
	Response model.Response
	// Err is returned instead of Response when non-nil.
	Err error
	// WaitForCancel blocks the call until ctx is done and returns ctx.Err().
	WaitForCancel bool
	// Started, if non-nil, is closed when the call begins.
	Started chan struct{}
	// BeforeReturn, if non-nil, runs just before the call returns.
	BeforeReturn func()
}

// ErrExhausted is returned when a scripted fake runs out of responses.
var ErrExhausted = errors.New("fake provider: no scripted responses left")

// New returns a fake replaying responses in order.
func New(responses ...Response) *Provider {
	return &Provider{responses: slices.Clone(responses)}
}

// NewFunc returns a fake that delegates to fn.
func NewFunc(fn func(ctx context.Context, req model.Request) (model.Response, error)) *Provider {
	return &Provider{handler: fn}
}

// Generate implements model.Provider.
func (f *Provider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	f.mu.Lock()
	f.requests = append(f.requests, CloneRequest(req))
	if f.handler != nil {
		f.mu.Unlock()
		return f.handler(ctx, req)
	}
	if f.next >= len(f.responses) {
		f.mu.Unlock()
		return model.Response{}, ErrExhausted
	}
	r := f.responses[f.next]
	f.next++
	f.mu.Unlock()

	if r.Started != nil {
		close(r.Started)
	}
	if r.BeforeReturn != nil {
		defer r.BeforeReturn()
	}
	if r.WaitForCancel {
		<-ctx.Done()
		return model.Response{}, ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	if r.Err != nil {
		return model.Response{}, r.Err
	}
	return r.Response, nil
}

// Requests returns deep copies of every request received, in arrival order.
func (f *Provider) Requests() []model.Request {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]model.Request, len(f.requests))
	for i, r := range f.requests {
		out[i] = CloneRequest(r)
	}
	return out
}

// Calls returns the number of Generate calls received.
func (f *Provider) Calls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.requests)
}

func CloneRequest(r model.Request) model.Request {
	r.Items = items.Clone(r.Items)
	r.HostedTools = model.CloneHostedTools(r.HostedTools)
	if r.Output != nil {
		o := *r.Output
		o.Schema = slices.Clone(o.Schema)
		r.Output = &o
	}
	r.Settings = model.CloneSettings(r.Settings)
	return r
}

// Chaining is a Provider that reports response chaining
// support as Supports says.
type Chaining struct {
	*Provider
	Supports bool
}

// SupportsResponseChaining implements ResponseChainingProvider.
func (c Chaining) SupportsResponseChaining() bool { return c.Supports }

// Hosted is a Provider that supports the hosted tools for
// which Supports returns true, or every hosted tool when Supports is nil.
// It counts the support checks it receives.
type Hosted struct {
	*Provider
	Supports func(model.HostedTool) bool
	checks   *int
}

// SupportsHostedTool implements HostedToolProvider.
func (h Hosted) SupportsHostedTool(t model.HostedTool) bool {
	*h.checks++
	return h.Supports == nil || h.Supports(t)
}

// NewHosted returns a Hosted that supports every hosted tool.
func NewHosted(responses ...Response) Hosted {
	return Hosted{Provider: New(responses...), checks: new(int)}
}

// Checks reports how many support checks h has received.
func (h Hosted) Checks() int { return *h.checks }

// NewChaining returns a Chaining that supports chaining.
func NewChaining(responses ...Response) Chaining {
	return Chaining{Provider: New(responses...), Supports: true}
}

// WithID returns resp with the response ID id.
func WithID(id string, resp model.Response) model.Response {
	resp.ID = id
	return resp
}

// TextResponse builds a valid single-text-output response.
func TextResponse(text string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}
}

// ResponseOf builds a response from outputs, in order.
func ResponseOf(outputs ...model.Output) model.Response {
	return model.Response{Output: outputs}
}

// TextOutput is a text output with provider identifier id.
func TextOutput(id, text string) model.Output {
	return model.Output{Kind: model.OutputText, ID: id, Text: &text}
}

// RefusalOutput is a refusal output with provider identifier id.
func RefusalOutput(id, text string) model.Output {
	return model.Output{Kind: model.OutputRefusal, ID: id, Text: &text}
}

// CallOutput is a function call output with provider identifier id.
func CallOutput(id string, c items.FunctionCall) model.Output {
	return model.Output{Kind: model.OutputFunctionCall, ID: id, ToolCall: &c}
}

// ReasoningOutput is a reasoning output with the given summaries and an
// opaque "test" provider payload.
func ReasoningOutput(id string, summary ...string) model.Output {
	return model.Output{Kind: model.OutputReasoning, ID: id, Reasoning: &items.Reasoning{
		Summary: summary, Provider: "test", Data: []byte(`{"enc":"abc"}`),
	}}
}

// ProviderOutput is a provider item output of type typ with object data.
func ProviderOutput(id, typ, data string) model.Output {
	return model.Output{Kind: model.OutputProviderItem, ID: id, Provider: &items.ProviderItem{
		Provider: "test", Type: typ, Data: []byte(data),
	}}
}

// WithUsage returns resp reporting the given input and output tokens.
func WithUsage(resp model.Response, input, output int64) model.Response {
	resp.Usage = &model.Usage{InputTokens: input, OutputTokens: output}
	return resp
}

// RunnerPkg is the import-path prefix of the runner package's functions in
// stacks.
const RunnerPkg = "github.com/gogol-ai/agents-go/runner."

// AssertNoSDKGoroutines fails if any goroutine in a runtime.Stack(all) dump
// was started by SDK (non-test) code.
func AssertNoSDKGoroutines(t *testing.T, stacks string) {
	t.Helper()
	for _, g := range leakcheck.Parse(stacks) {
		t.Errorf("goroutine started by SDK code:\n%s", g)
	}
}

// Stream is one scripted streamed reply of StreamingProvider.
type Stream struct {
	// Deltas are yielded first, in order.
	Deltas []model.StreamEvent
	// Response is yielded as the completed event, and returned by Generate.
	Response model.Response
	// Err, if set, is yielded after the deltas instead of the completion
	// (and returned by Generate).
	Err error
	// WaitForCancel blocks after the deltas until ctx is done and then
	// yields ctx.Err().
	WaitForCancel bool
	// NoCompletion ends the stream after the deltas.
	NoCompletion bool
	// Extra events are yielded after the completed event.
	Extra []model.StreamEvent
	// Raw, if set, replaces the whole stream: every event is yielded as is.
	Raw []model.StreamEvent
}

// StreamingProvider is a deterministic model.StreamingProvider. Generate
// and GenerateStream consume the same script, so one script can drive both a
// streaming and a non-streaming Run. It is safe for concurrent use.
type StreamingProvider struct {
	mu        sync.Mutex
	script    []Stream
	next      int
	requests  []model.Request
	generates int
	streams   int
	cleanups  int
	// OnYield, if set, is called just before each yield.
	OnYield func(model.StreamEvent)
	// AfterYield, if set, is called after each yield returns true.
	AfterYield func(model.StreamEvent)
}

// NewStreaming returns a fake replaying script in order.
func NewStreaming(script ...Stream) *StreamingProvider {
	return &StreamingProvider{script: slices.Clone(script)}
}

func (f *StreamingProvider) take(req model.Request) (Stream, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, CloneRequest(req))
	if f.next >= len(f.script) {
		return Stream{}, false
	}
	s := f.script[f.next]
	f.next++
	return s, true
}

// Generate implements model.Provider.
func (f *StreamingProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	f.mu.Lock()
	f.generates++
	f.mu.Unlock()
	s, ok := f.take(req)
	switch {
	case !ok:
		return model.Response{}, ErrExhausted
	case ctx.Err() != nil:
		return model.Response{}, ctx.Err()
	case s.Err != nil:
		return model.Response{}, s.Err
	}
	return s.Response, nil
}

// GenerateStream implements model.StreamingProvider.
func (f *StreamingProvider) GenerateStream(ctx context.Context, req model.Request) iter.Seq2[model.StreamEvent, error] {
	f.mu.Lock()
	f.streams++
	f.mu.Unlock()
	s, ok := f.take(req)
	return func(yield func(model.StreamEvent, error) bool) {
		defer func() {
			f.mu.Lock()
			f.cleanups++
			f.mu.Unlock()
		}()
		if !ok {
			yield(model.StreamEvent{}, ErrExhausted)
			return
		}
		send := func(ev model.StreamEvent) bool {
			if f.OnYield != nil {
				f.OnYield(ev)
			}
			if !yield(ev, nil) {
				return false
			}
			if f.AfterYield != nil {
				f.AfterYield(ev)
			}
			return true
		}
		if s.Raw != nil {
			for _, ev := range s.Raw {
				if !send(ev) {
					return
				}
			}
			return
		}
		for _, ev := range s.Deltas {
			if ctx.Err() != nil {
				yield(model.StreamEvent{}, ctx.Err())
				return
			}
			if !send(ev) {
				return
			}
		}
		switch {
		case s.WaitForCancel:
			<-ctx.Done()
			yield(model.StreamEvent{}, ctx.Err())
			return
		case s.Err != nil:
			yield(model.StreamEvent{}, s.Err)
			return
		case s.NoCompletion:
			return
		}
		resp := s.Response
		if !send(model.StreamEvent{Kind: model.StreamCompleted, Response: &resp}) {
			return
		}
		for _, ev := range s.Extra {
			if !send(ev) {
				return
			}
		}
	}
}

// Requests returns copies of every request received, in order.
func (f *StreamingProvider) Requests() []model.Request {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]model.Request, len(f.requests))
	for i, r := range f.requests {
		out[i] = CloneRequest(r)
	}
	return out
}

// Counts returns the number of Generate calls, GenerateStream calls, and
// completed stream cleanups.
func (f *StreamingProvider) Counts() (generates, streams, cleanups int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.generates, f.streams, f.cleanups
}

// TextDeltas returns one text delta per chunk for output 0.
func TextDeltas(chunks ...string) []model.StreamEvent {
	out := make([]model.StreamEvent, len(chunks))
	for i, c := range chunks {
		out[i] = model.StreamEvent{Kind: model.StreamTextDelta, Delta: c}
	}
	return out
}

// TextStream streams chunks and completes with their concatenation.
func TextStream(chunks ...string) Stream {
	return Stream{Deltas: TextDeltas(chunks...), Response: TextResponse(strings.Join(chunks, ""))}
}

// CallsStream completes with calls, without deltas.
func CallsStream(cs ...items.FunctionCall) Stream {
	return Stream{Response: CallsResponse(cs...)}
}

// SameItem reports whether two items are deeply equal. Items hold slices,
// so == does not apply to them.
func SameItem(a, b items.Item) bool { return reflect.DeepEqual(a, b) }

// CallsResponse is a response whose outputs are the given function calls.
func CallsResponse(calls ...items.FunctionCall) model.Response {
	out := make([]model.Output, len(calls))
	for i := range calls {
		c := calls[i]
		out[i] = model.Output{Kind: model.OutputFunctionCall, ToolCall: &c}
	}
	return model.Response{Output: out}
}
