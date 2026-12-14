package runner

import (
	"errors"
	"fmt"
	"iter"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// Stream errors.
var (
	// ErrStreamClosed reports that the consumer stopped iterating a
	// [RunStream] (break, return, or panic) before it finished. The Run
	// stopped at that point and is not successful; with a Session nothing
	// was persisted.
	ErrStreamClosed = errors.New("stream closed before the run finished")

	// ErrStreamNotFinished reports that [RunStream.Result] was called before
	// the stream finished, including from inside the loop body. It is a
	// usage error and never the outcome of a Run.
	ErrStreamNotFinished = errors.New("stream has not finished")
)

var errStreamClosed = fmt.Errorf("agents: %w", ErrStreamClosed)

// StreamEvent is one event of a streaming Run. The set of event types is
// closed: [RawModelEvent], [ItemEvent], [AgentUpdatedEvent],
// [ApprovalRequestedEvent], and [RunFinishedEvent]. Switch on the concrete
// type. Application API. Events are values delivered to the consumer's loop
// body, on the goroutine that ranges over the stream: they are not shared
// between consumers, so they need no synchronization, and the consumer may
// keep them after the loop. What they reference is documented per type;
// unless it says otherwise it is an independent copy that the consumer owns.
type StreamEvent interface{ isStreamEvent() }

// RawModelEvent forwards one incremental event of a streaming provider, as
// produced, for the root execution. It is informational and provisional:
// deltas never become history, cannot be retracted, and may arrive before
// input guardrails running in parallel or output guardrails have passed.
// Deltas of a response that is later rejected, by validation or by a
// guardrail, are delivered too. Only [ItemEvent]s report accepted content. Only providers implementing [model.StreamingProvider] produce them;
// the SDK never fabricates deltas.
type RawModelEvent struct {
	// AgentID identifies the Agent whose model produced the event.
	AgentID runinfo.AgentID
	// Event is the provider's event. Its Kind is a delta kind.
	Event model.StreamEvent
}

// ItemEventName identifies what an [ItemEvent] reports. It is an immutable
// string value.
type ItemEventName string

// Item event names.
const (
	// ItemEventMessageOutput reports assistant text, or a refusal that
	// accompanied function calls, accepted into history.
	ItemEventMessageOutput ItemEventName = "message_output_created"
	// ItemEventReasoning reports a reasoning item accepted into history. On
	// a final turn it is delivered only once the answer was accepted.
	ItemEventReasoning ItemEventName = "reasoning_item_created"
	// ItemEventProviderItem reports a provider item (work the provider
	// completed on its side) accepted into history. Unlike
	// [ItemEventToolCalled] it promises nothing will execute. This name is
	// specific to the Go SDK.
	ItemEventProviderItem ItemEventName = "provider_item_created"
	// ItemEventToolCalled reports a validated tool.Function or AgentTool
	// call. It is delivered only after the whole batch passed validation,
	// before any of its handlers runs.
	ItemEventToolCalled ItemEventName = "tool_called"
	// ItemEventToolOutput reports a tool call's result, correlated by
	// CallID, possibly a generic error result.
	ItemEventToolOutput ItemEventName = "tool_output"
	// ItemEventHandoffRequested reports an accepted handoff call.
	ItemEventHandoffRequested ItemEventName = "handoff_requested"
	// ItemEventHandoffOccurred reports the handoff's transfer record. An
	// [AgentUpdatedEvent] for the destination follows.
	ItemEventHandoffOccurred ItemEventName = "handoff_occurred"
)

// ItemEvent reports an item accepted into the root execution's history,
// delivered right after it was appended. Accepted is not persisted: with a
// Session, items are committed only when the Run completes.
type ItemEvent struct {
	// AgentID identifies the Agent that was current when the item was
	// produced.
	AgentID runinfo.AgentID
	// Name says what the item is.
	Name ItemEventName
	// Item is an independent copy of the history item.
	Item items.Item
	// ToolType is set for tool-called and tool-output events.
	ToolType tool.Type
}

// AgentUpdatedEvent reports the Agent that now runs: the starting Agent at
// the beginning of the Run, and the destination after each handoff.
type AgentUpdatedEvent struct {
	// Agent is the Agent itself, shared with the Run and the application,
	// not a copy. Agents are immutable, so it is safe to keep and use.
	Agent *agent.Agent
}

// RunFinishedEvent is the last event of a stream that ran to its end.
// Exactly one of Result and Err is non-nil, and they are the values
// [RunStream.Result] returns: the same *agent.Result pointer, not a copy, so
// changes to the result through one are visible through the other. The
// error matches what the corresponding Run method would return (see
// [Runner.Run]), and an [ErrStreamClosed] error never appears here.
type RunFinishedEvent struct {
	Result *agent.Result
	Err    error
}

func (RawModelEvent) isStreamEvent()     {}
func (ItemEvent) isStreamEvent()         {}
func (AgentUpdatedEvent) isStreamEvent() {}
func (RunFinishedEvent) isStreamEvent()  {}

type streamState int

const (
	streamNotStarted streamState = iota
	streamRunning
	streamFinished
	streamClosed
)

// RunStream is a streaming Run created by [Runner.RunStreamed] or
// [Runner.ResumeStreamed]. A zero RunStream yields no events and its
// Result reports [ErrStreamNotFinished].
//
// Nothing runs until [RunStream.Events] is ranged over. The Run then
// executes inside the iteration, on the consumer's goroutine: each event is
// passed to the loop body and the Run continues only when the body returns.
// No goroutine is started, at most one event is in flight, and a slow
// consumer slows the Run. A RunStream holds no resources outside the
// iteration, so it needs no Close.
//
// A RunStream must be used by one goroutine at a time. Applications that
// prefer pull-style iteration can use iter.Pull(stream.Events()); they then
// own the returned stop function and must call it.
//
// Application API. Concurrency: not concurrent-safe; Events and Result need
// external synchronization against each other, and the Run's callbacks run
// on the goroutine that ranges. Lifecycle: single-use; the Run executes at
// most once, in the first range over Events. Cancelling the context given to
// the Run method stops the Run at its next check, which delivers a
// [RunFinishedEvent] whose error matches the context's error, and a
// provider stream that is open is released before the iteration returns.
type RunStream struct {
	run    func(emit func(StreamEvent) bool) (*agent.Result, error)
	state  streamState
	result *agent.Result
	err    error
}

// Events returns the stream's events. It can be ranged over once; later
// ranges yield nothing, as does a nil stream.
//
// A stream that runs to its end delivers a [RunFinishedEvent] last. If the
// loop body stops early (break, return, or panic), the Run stops at that
// point: it starts no further model call, tool call, handoff, or Session
// operation and releases the active provider stream, and [RunStream.Result]
// reports [ErrStreamClosed]. If it stops at an [ApprovalRequestedEvent], the
// Run has already paused: the error also matches [*InterruptedError] (with
// errors.As), whose State resumes as usual.
func (s *RunStream) Events() iter.Seq[StreamEvent] {
	return func(yield func(StreamEvent) bool) {
		if s == nil || s.run == nil || s.state != streamNotStarted {
			return
		}
		s.state = streamRunning
		stopped := false
		defer func() {
			// Reached with streamRunning only when the body panicked.
			if s.state == streamRunning {
				s.state, s.result, s.err = streamClosed, nil, errStreamClosed
			}
		}()
		res, err := s.run(func(ev StreamEvent) bool {
			if stopped {
				return false
			}
			if !yield(ev) {
				stopped = true
			}
			return !stopped
		})
		if stopped {
			s.state, s.result, s.err = streamClosed, nil, errStreamClosed
			// Stopping at an ApprovalRequestedEvent must not lose the paused
			// Run: keep the InterruptedError reachable with errors.As.
			var ie *InterruptedError
			if errors.As(err, &ie) {
				s.err = fmt.Errorf("%w; %w", errStreamClosed, ie)
			}
			// The tokens the Run spent before the consumer left stay known.
			if u, ok := UsageFromError(err); ok {
				s.err = &runUsageError{err: s.err, usage: u, known: true}
			}
			return
		}
		if err != nil {
			res = nil
		}
		s.state, s.result, s.err = streamFinished, res, err
		yield(RunFinishedEvent{Result: res, Err: err})
	}
}

// Result returns the outcome of a finished stream: the agent.Result with a nil
// error, or a nil result with the Run's error, identical to the
// [RunFinishedEvent]. It returns an error matching [ErrStreamClosed] if the
// consumer stopped early, and one matching [ErrStreamNotFinished] if the
// stream has not finished yet, or for a nil or zero stream. The returned
// result is the Run's own, shared with the [RunFinishedEvent]; see
// [agent.Result] for what it owns. Result may be called any number of times and
// returns the same values; it is not safe to call concurrently with Events.
func (s *RunStream) Result() (*agent.Result, error) {
	if s == nil {
		return nil, fmt.Errorf("agents: %w: nil stream", ErrStreamNotFinished)
	}
	switch s.state {
	case streamFinished, streamClosed:
		return s.result, s.err
	default:
		return nil, fmt.Errorf("agents: %w", ErrStreamNotFinished)
	}
}
