package model

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"iter"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
)

// Provider executes model requests.
//
// Generate receives the Run context unchanged and must honor its
// cancellation and deadline during any blocking operation; the Runner cannot
// safely abandon a call that ignores cancellation.
//
// A provider shared by concurrent runs must be safe for concurrent calls to
// Generate. The Runner does not serialize calls. Concurrency category of the
// interface: conditionally safe; it depends on the implementation, which
// documents its own category. Providers must treat the
// request as read-only; the request holds copies, so mutating it cannot
// corrupt run state, but such mutations are not supported. A provider that
// keeps request data beyond the call (or beyond the end of a stream) copies
// it first. The response a provider returns is read by the SDK after
// Generate returns; the provider must not modify it afterwards, and the
// SDK copies whatever it records ([Interpret]). A nil provider is not valid
// where a Provider is required (a Runner, a [MultiProvider] route): the
// constructors reject it with their invalid-configuration errors.
//
// A provider supplied with WithProvider remains owned by the application:
// the Runner never closes or otherwise releases it.
//
// Handoffs and AgentTools need no provider support beyond function calling:
// they appear in [Request.Tools] as ordinary tool definitions, and the
// model requests one with a [OutputFunctionCall] output. A nested
// AgentTool execution calls the same provider with its own requests.
//
// Structured outputs need no provider support either: [Request.Output]
// is a hint the provider may map to a native feature, and the SDK validates
// every structured final answer, which arrives as a [OutputText] output.
//
// Besides text and function calls, a provider may return reasoning
// ([OutputReasoning]), refusals ([OutputRefusal]), and work it
// completed on its side ([OutputProviderItem]), each with an optional
// [Output.ID]. It must return every action that needs the application,
// such as a computer action or an approval request, under a kind the SDK
// does not define, so that the Run rejects it: the SDK cannot tell an action
// mislabeled as a provider item from completed work, and records it without
// acting on it. [Request.Items] carries every accepted item of every
// kind, possibly produced by another provider; a provider sends the items
// its service understands and documents whether it drops or rejects the
// rest.
//
// A provider that can offer tools its service runs itself implements
// [HostedToolProvider]; such tools arrive in [Request.HostedTools],
// and the work the service did for them comes back as provider items.
//
// A provider that passes requests on to other providers by model name
// implements [Router], as [MultiProvider] does, so that the Runner can
// check each Agent against the provider that will serve it.
//
// A user item may carry images and files in [items.Item.Content], after its
// Text. A provider sends every part to its service in order, or fails the
// request with an error before contacting the service; it never drops a
// part silently, and it documents the part kinds and sources it supports.
//
// [Request.Settings] carries the effective [Settings] as hints: a
// provider maps the ones it supports to its own parameters, ignores or
// rejects the rest, and documents which. A provider may report token usage
// in [Response.Usage]; both are optional, so a provider that knows
// neither stays valid.
//
// For reasoning and provider items of another provider, sending only what its
// service understands usually means leaving them out. The SDK cannot detect a
// provider that ignores [items.Item.Content], so applications should check
// that the provider they use supports content parts.
type Provider interface {
	Generate(ctx context.Context, request Request) (Response, error)
}

// Request is a provider-neutral model invocation. It is built from the
// Run's current Agent, which changes after a handoff.
//
// Every slice, map, pointer, and json.RawMessage in a Request that the Runner
// delivers is an independent copy made for that call (Items, Tools with
// their Parameters and Native, HostedTools with their Config, Output with its
// Schema, and Settings with all of its pointers, maps and Retry), except that
// function values such as [Retry.ShouldRetry] are shared. Concurrency: not
// concurrent-safe (plain data). The zero Request has no Model; a provider
// rejects it.
type Request struct {
	// Model is the current Agent's model identifier.
	Model string
	// Instructions are the current Agent's resolved instructions. May be empty.
	Instructions string
	// Items is an independent snapshot of the ordered conversation history,
	// including earlier tool calls and their results and any reasoning,
	// refusal, and provider items, with their IDs. A handoff is recorded
	// as an [items.ItemToolCall] answered by an [items.ItemToolResult] whose Output is
	// {"assistant":"<destination agent name>"}.
	Items []items.Item
	// Tools lists the operations the model may call: the current Agent's
	// function tools, then its AgentTools, then its handoffs, each in
	// registration order. An AgentTool's Parameters accept only an object
	// with one string field "input"; a handoff's accept only an empty
	// object. Tools is nil for an Agent without any of them.
	Tools []ToolDefinition
	// HostedTools lists the current Agent's hosted tools in registration
	// order, as independent copies; nil when it has none. They are tools
	// the provider's service runs itself and are never part of Tools. The
	// SDK passes only hosted tools the provider reported support for (see
	// [HostedToolProvider]); a provider called directly fails a request
	// with a hosted tool it cannot send, and never drops one silently.
	HostedTools []HostedTool
	// Output is the current Agent's output schema, or nil when the Agent
	// answers in plain text. Providers may map it to a native structured
	// output feature; the SDK does not rely on that and validates every
	// structured final answer itself. The answer still arrives as a
	// [OutputText] output.
	Output *OutputSchema
	// Settings are the effective model settings of the current Agent: the
	// Runner's defaults overridden by the Agent's own (see [Settings]),
	// as an independent copy. The zero value means no settings. They are
	// hints the provider maps to its own parameters; a provider documents
	// which it honors. ToolChoice is unset when both Tools and HostedTools
	// are nil, and a forced choice is dropped after the Agent used tools
	// (see [ToolChoice]).
	Settings Settings
	// PreviousResponseID, when not empty, is the ID of an earlier response
	// whose conversation the provider's service holds: Items then holds only
	// the items accepted after that response's own outputs, and the provider
	// continues from it. When empty, Items is the full history. The SDK sets
	// it only for a [ResponseChainingProvider] that reports support, either
	// with WithResponseChaining or for a [items.Message] with PreviousResponseID.
	// Hooks see the same, possibly shorter, Items.
	PreviousResponseID string
}

// ResponseChainingProvider is a [Provider] that can continue from an
// earlier response its service stores, so requests carry only new items
// (see [Request.PreviousResponseID]).
//
// SupportsResponseChaining reports whether the provider honors
// PreviousResponseID. The SDK sends a chained request only when it returns
// true; a provider that does not implement this interface, or returns
// false, always receives the full history. A wrapping provider that changes
// requests or history must report what it actually supports, not forward
// the wrapped provider's answer unchanged. The method must be cheap,
// side-effect free, and safe for concurrent calls (conditionally safe: on the
// implementation).
type ResponseChainingProvider interface {
	Provider
	SupportsResponseChaining() bool
}

// OutputSchema describes an Agent's expected structured final answer to the
// model. See output.TypeOf and output.Type.ModelSchema.
//
// Schema is shared by plain copies of the struct; the Request a provider
// receives holds its own copy. Concurrency: not concurrent-safe (plain data).
// The zero value has no schema and does not describe an answer.
type OutputSchema struct {
	// Name is the schema name, "final_output" by default.
	Name string
	// Schema is the JSON Schema of the answer (a copy). Its root is an
	// object type.
	Schema json.RawMessage
	// Strict is the strict-mode hint. The SDK does not check that Schema
	// fits any provider's strict-mode subset.
	Strict bool
}

// ToolDefinition describes a callable function tool, AgentTool, or handoff to
// the model.
//
// Parameters and Native are shared by plain copies of the struct; the Request
// a provider receives holds its own copies, and a provider must not modify
// them. Concurrency: not concurrent-safe (plain data). The zero value has no
// name and is not a valid definition.
type ToolDefinition struct {
	Name        string
	Description string
	// Parameters is the tool's JSON Schema for its arguments (a copy).
	Parameters json.RawMessage
	// Native is the tool's native form hint ([tool.WithNativeForm]), or nil. A
	// provider that does not recognize it offers the tool as an ordinary
	// function.
	Native *NativeForm
}

// Response is a provider-neutral model result.
//
// A provider fills it with memory it owns until it returns it, and it must not
// modify that memory afterwards. [Interpret] reads it and copies what it
// keeps, so a Response is not retained by the SDK. Usage is shared by plain
// copies of the struct. Concurrency: not concurrent-safe (plain data). The
// zero Response has no outputs and is invalid ([ErrInvalidResponse]).
type Response struct {
	// ID is an optional provider-assigned response identifier.
	ID string
	// Output holds the model outputs in order. It must not be empty.
	Output []Output
	// Usage is the token usage of this invocation, or nil when the provider
	// reports none. A negative count makes the response invalid
	// ([ErrInvalidResponse]). In a streamed invocation it is read from
	// the completed response only.
	Usage *Usage
}

// Output is one tagged output of a model response.
//
// Its pointers, Annotations, and Payload belong to the provider that built it
// (see [Response]); [Interpret] copies them. Concurrency: not
// concurrent-safe (plain data). The zero Output has no kind and is invalid.
type Output struct {
	// Kind identifies the output. It must not be empty.
	Kind string
	// ID is the provider's optional opaque identifier for this output. It is
	// copied into the history item made from the output and replayed with it;
	// the SDK never checks it for uniqueness.
	ID string
	// Text holds the content of a OutputText or OutputRefusal
	// output and must be non-nil for those kinds. A non-nil pointer to "" is
	// a valid empty value. It must be nil for other kinds.
	Text *string
	// Annotations holds the annotations of a OutputText output's Text,
	// such as citations, or nil. It must be empty for every other kind. An
	// invalid annotation (see [items.Annotation]) makes the response invalid
	// ([ErrInvalidResponse]).
	Annotations []items.Annotation
	// Payload is reserved for provider-neutral serialized action data of
	// kinds the SDK does not define. Its presence never authorizes
	// execution. It must be absent for every supported kind.
	Payload json.RawMessage
	// ToolCall holds the call of a OutputFunctionCall output and must be
	// non-nil for that kind. It must be nil for other kinds.
	ToolCall *items.FunctionCall
	// Reasoning holds the reasoning of a OutputReasoning output and
	// must be non-nil for that kind. It must be nil for other kinds.
	Reasoning *items.Reasoning
	// Provider holds the item of a OutputProviderItem output and must
	// be non-nil for that kind. It must be nil for other kinds.
	Provider *items.ProviderItem
}

// Supported output kinds. Responses containing any other kind are rejected
// with [ErrUnsupportedAction] and never executed.
//
// A response with function calls is a tool turn; any text, refusal,
// reasoning, and provider item outputs it has are recorded as history in
// order. A response without function calls must contain exactly one final
// message, a text or a refusal output, and may contain reasoning and
// provider item outputs anywhere.
const (
	// OutputText is assistant text.
	OutputText = "text"
	// OutputFunctionCall is a request to call a function tool, or to
	// perform a handoff when its name is one of the current Agent's
	// handoffs.
	OutputFunctionCall = "function_call"
	// OutputReasoning is model reasoning ([items.Reasoning]). It is recorded
	// and replayed, never executed or treated as final output.
	OutputReasoning = "reasoning"
	// OutputRefusal is text with which the model declined to answer.
	// As the final message of a response it ends the Run with a
	// *RefusalError; in a tool turn it is recorded like text.
	OutputRefusal = "refusal"
	// OutputProviderItem is work the provider completed on its side
	// ([items.ProviderItem]). It is recorded and replayed, never executed.
	OutputProviderItem = "provider_item"
)

// Turn is an accepted, interpreted model response.
//
// A Turn is independent of the Response it was made from: its Calls and Items
// are deep copies, and Calls and Items do not share memory with each other
// either, so the caller owns and may modify all of it. Concurrency: not
// concurrent-safe (plain data). The zero Turn is a final turn with empty text.
type Turn struct {
	// Calls are the requested function Calls in order. When empty, the
	// response is final and final holds the text of its final message.
	Calls []items.FunctionCall
	Final string
	// Refusal reports that the final message of a response without calls
	// is a Refusal; final then holds the Refusal text.
	Refusal bool
	// Items are the response's outputs as history Items, in response order.
	// On a final turn they include the final message as an assistant item
	// (or refusal item) at its position; they are recorded only once the
	// answer is accepted.
	Items []items.Item
}

// Interpret validates resp and classifies it.
//
// Structural problems yield ErrInvalidResponse and take precedence over
// unsupported kinds, which yield ErrUnsupportedAction. A response with
// function calls is a tool turn: its text, refusal, reasoning, and provider
// outputs are kept as history, not treated as final. A response without calls
// must have exactly one final message, text or refusal; multiple text outputs
// are rejected rather than joined. Error messages name kinds and indexes,
// never content.
//
// Errors match [ErrInvalidResponse] or [ErrUnsupportedAction] with
// [errors.Is]; the zero Response is [ErrInvalidResponse]. Interpret does not
// modify resp, keeps no reference to it, and returns data that shares no memory
// with it (see [Turn]). It is a pure function, safe for concurrent use on a
// resp nobody modifies.
func Interpret(resp Response) (Turn, error) {
	if len(resp.Output) == 0 {
		return Turn{}, fmt.Errorf("agents: %w: response has no outputs", ErrInvalidResponse)
	}

	var (
		turn        Turn
		texts       int
		refusals    int
		unsupported int
		firstKind   string
	)
	for i, out := range resp.Output {
		switch out.Kind {
		case "":
			return Turn{}, fmt.Errorf("agents: %w: output %d has no kind", ErrInvalidResponse, i)
		case OutputText, OutputRefusal:
			name := "text"
			if out.Kind == OutputRefusal {
				name = "refusal"
			}
			if out.Text == nil {
				return Turn{}, fmt.Errorf("agents: %w: %s output %d has no text", ErrInvalidResponse, name, i)
			}
			if out.fields()&^(outputText|outputAnnotations) != 0 {
				return Turn{}, fmt.Errorf("agents: %w: %s output %d carries non-text data", ErrInvalidResponse, name, i)
			}
			if len(out.Annotations) > 0 {
				if out.Kind == OutputRefusal {
					return Turn{}, fmt.Errorf("agents: %w: refusal output %d carries annotations", ErrInvalidResponse, i)
				}
				if reason := items.AnnotationsError(*out.Text, out.Annotations); reason != "" {
					return Turn{}, fmt.Errorf("agents: %w: text output %d: %s", ErrInvalidResponse, i, reason)
				}
			}
			kind := items.ItemAssistant
			if out.Kind == OutputRefusal {
				kind = items.ItemRefusal
				refusals++
				turn.Refusal = true
			} else {
				texts++
			}
			turn.Final = *out.Text
			turn.Items = append(turn.Items, items.Item{Kind: kind, ID: out.ID, Text: *out.Text, Annotations: items.CloneAnnotations(out.Annotations)})
		case OutputFunctionCall:
			c := out.ToolCall
			switch {
			case c == nil:
				return Turn{}, fmt.Errorf("agents: %w: function call output %d has no call", ErrInvalidResponse, i)
			case out.fields()&^outputToolCall != 0:
				return Turn{}, fmt.Errorf("agents: %w: function call output %d carries unrelated data", ErrInvalidResponse, i)
			case c.ID == "":
				return Turn{}, fmt.Errorf("agents: %w: function call output %d has no call ID", ErrInvalidResponse, i)
			case c.Name == "":
				return Turn{}, fmt.Errorf("agents: %w: function call output %d has no tool name", ErrInvalidResponse, i)
			case !json.Valid(c.Arguments):
				return Turn{}, fmt.Errorf("agents: %w: function call output %d has invalid JSON arguments", ErrInvalidResponse, i)
			case c.Native != nil && !items.NativeCallValid(*c.Native):
				return Turn{}, fmt.Errorf("agents: %w: function call output %d has invalid native call data", ErrInvalidResponse, i)
			}
			call := items.CloneCall(*c)
			turn.Calls = append(turn.Calls, items.CloneCall(call))
			turn.Items = append(turn.Items, items.Item{Kind: items.ItemToolCall, ID: out.ID, ToolCall: &call})
		case OutputReasoning:
			switch {
			case out.Reasoning == nil:
				return Turn{}, fmt.Errorf("agents: %w: reasoning output %d has no reasoning", ErrInvalidResponse, i)
			case out.fields()&^outputReasoning != 0:
				return Turn{}, fmt.Errorf("agents: %w: reasoning output %d carries unrelated data", ErrInvalidResponse, i)
			case !items.ReasoningValid(*out.Reasoning):
				return Turn{}, fmt.Errorf("agents: %w: reasoning output %d has invalid provider data", ErrInvalidResponse, i)
			}
			turn.Items = append(turn.Items, items.Item{Kind: items.ItemReasoning, ID: out.ID, Reasoning: items.CloneReasoning(out.Reasoning)})
		case OutputProviderItem:
			switch {
			case out.Provider == nil:
				return Turn{}, fmt.Errorf("agents: %w: provider item output %d has no item", ErrInvalidResponse, i)
			case out.fields()&^outputProvider != 0:
				return Turn{}, fmt.Errorf("agents: %w: provider item output %d carries unrelated data", ErrInvalidResponse, i)
			case !items.ProviderItemValid(*out.Provider):
				return Turn{}, fmt.Errorf("agents: %w: provider item output %d needs a provider, a type, and object data",
					ErrInvalidResponse, i)
			}
			turn.Items = append(turn.Items, items.Item{Kind: items.ItemProvider, ID: out.ID, Provider: items.CloneProviderItem(out.Provider)})
		default:
			if unsupported == 0 {
				firstKind = out.Kind
			}
			unsupported++
		}
	}

	if unsupported > 0 {
		return Turn{}, fmt.Errorf("agents: %w: %d output(s) of unsupported kind, first %q",
			ErrUnsupportedAction, unsupported, errfmt.Truncate(firstKind, errfmt.MaxKindInError))
	}
	if len(turn.Calls) > 0 {
		turn.Final, turn.Refusal = "", false
		return turn, nil
	}
	if texts+refusals != 1 {
		return Turn{}, fmt.Errorf("agents: %w: expected exactly one final text or refusal output, got %d text and %d refusal",
			ErrInvalidResponse, texts, refusals)
	}
	return turn, nil
}

// payloadAbsent reports whether p carries no data: empty, whitespace, or a
// JSON null, as adapters commonly emit for unset optional fields.
func payloadAbsent(p json.RawMessage) bool {
	t := bytes.TrimSpace(p)
	return len(t) == 0 || bytes.Equal(t, []byte("null"))
}

// StreamingProvider is a [Provider] that can also stream a response
// incrementally. It is an optional capability, detected with a type
// assertion: streaming Runs (Runner.RunStreamed) use GenerateStream for the
// root execution, while non-streaming Runs and nested AgentTool executions
// always use Generate.
//
// GenerateStream receives the same request as Generate and returns a
// sequence of events: zero or more delta events
// ([StreamTextDelta], [StreamFunctionCallArgumentsDelta],
// [StreamReasoningSummaryDelta]), then
// exactly one [StreamCompleted] event carrying the full response, then
// the end of the sequence. Yielding a non-nil error ends the stream as a
// provider failure.
//
// The completed response is authoritative: the SDK validates it exactly like
// a Generate response and builds history (including reasoning), tool calls,
// handoffs, and the final output only from it. Deltas are forwarded to the application and never
// become history; the SDK does not check that they add up to the completed
// response.
//
// When yield returns false, or ctx is done, the iterator must stop and
// release its resources (for example an HTTP response body) before
// returning. Deferred cleanup inside the iterator function runs on every
// exit path. The sequence is consumed once, on the Run's goroutine.
//
// Lifecycle: the returned sequence is single-use (one execution of one
// request; ranging over it again is not supported). It owns what it opens (a
// connection, a response body) until it stops, which it does on the first of
// the end of the stream, an error, yield returning false, or ctx being done.
// The category of the interface is conditionally safe: on the
// implementation, which must allow concurrent GenerateStream calls (see
// [Provider]).
type StreamingProvider interface {
	Provider
	GenerateStream(ctx context.Context, request Request) iter.Seq2[StreamEvent, error]
}

// Model stream event kinds.
const (
	// StreamTextDelta is a fragment of a text output.
	StreamTextDelta = "text_delta"
	// StreamFunctionCallArgumentsDelta is a fragment of a function
	// call's JSON arguments. It never triggers execution.
	StreamFunctionCallArgumentsDelta = "function_call_arguments_delta"
	// StreamReasoningSummaryDelta is a fragment of a reasoning
	// output's summary text. Like other deltas it is provisional and never
	// becomes history.
	StreamReasoningSummaryDelta = "reasoning_summary_delta"
	// StreamCompleted ends a stream and carries the full response.
	StreamCompleted = "completed"
)

// StreamEvent is one provider-neutral event of a streamed model
// response. Only the completed event holds a pointer, to a Response the
// provider must not modify after yielding it. Concurrency: not
// concurrent-safe (plain data). The zero value has no kind and is rejected by
// [Consume].
type StreamEvent struct {
	// Kind identifies the event; see the Stream* constants.
	Kind string
	// OutputIndex is the index of the output this delta belongs to in the
	// eventual [Response.Output].
	OutputIndex int
	// Delta is the text, argument, or reasoning summary fragment of a delta
	// event.
	Delta string
	// CallID optionally identifies the function call of an argument delta.
	CallID string
	// Response is the full response of a StreamCompleted event and
	// must be nil for other kinds.
	Response *Response
}

// Consume drains a provider stream, forwarding each delta to
// onDelta (which may be nil), and returns the completed response. If onDelta
// returns false the stream is abandoned at once and stopped is true. Provider
// errors are wrapped as provider failures; protocol violations yield
// ErrInvalidStream.
//
// Errors: a provider error is wrapped with %w, so errors.Is and errors.As
// reach it; a protocol violation matches [ErrInvalidStream] (and so
// [ErrInvalidResponse]); a nil seq is such a violation, not a panic. Delta
// events are passed to onDelta, synchronously, on the caller's goroutine, in
// order; the callback must not call back into seq. When onDelta returns
// false, Consume stops ranging at once (the iterator runs its cleanup before
// Consume returns) and returns stopped == true with a zero Response.
// Consume has no context: the iterator ends the stream when its own ctx is
// done and yields the error, which Consume returns. The Response it returns
// shares its slices and pointers with the one the provider yielded (the
// struct itself is copied); the provider must not modify it afterwards. seq is
// single-use: Consume ranges over it once. Consume keeps no state and may run
// concurrently on different sequences.
func Consume(seq iter.Seq2[StreamEvent, error], onDelta func(StreamEvent) bool) (resp Response, stopped bool, err error) {
	if seq == nil {
		return Response{}, false, fmt.Errorf("agents: %w: provider returned a nil stream", ErrInvalidStream)
	}
	var completed *Response
	n := 0
	for ev, perr := range seq {
		if perr != nil {
			return Response{}, false, fmt.Errorf("agents: model provider failed: %w", perr)
		}
		if completed != nil {
			return Response{}, false, fmt.Errorf("agents: %w: event %d follows the completed event", ErrInvalidStream, n)
		}
		switch ev.Kind {
		case StreamTextDelta, StreamFunctionCallArgumentsDelta, StreamReasoningSummaryDelta:
			if ev.Response != nil {
				return Response{}, false, fmt.Errorf("agents: %w: delta event %d carries a response", ErrInvalidStream, n)
			}
			if onDelta != nil && !onDelta(ev) {
				return Response{}, true, nil
			}
		case StreamCompleted:
			if ev.Response == nil || ev.Delta != "" || ev.CallID != "" {
				return Response{}, false, fmt.Errorf("agents: %w: completed event %d must carry only a response", ErrInvalidStream, n)
			}
			r := *ev.Response
			completed = &r
		default:
			return Response{}, false, fmt.Errorf("agents: %w: event %d has unsupported kind %q",
				ErrInvalidStream, n, errfmt.Truncate(ev.Kind, errfmt.MaxKindInError))
		}
		n++
	}
	if completed == nil {
		return Response{}, false, fmt.Errorf("agents: %w: stream ended without a completed event", ErrInvalidStream)
	}
	return *completed, false, nil
}

// outputFields is a set of the data fields a Output carries.
type outputFields uint8

const (
	outputText outputFields = 1 << iota
	outputAnnotations
	outputPayload
	outputToolCall
	outputReasoning
	outputProvider
)

// fields reports which data fields out carries, so that each kind can
// reject the fields of other kinds.
func (out Output) fields() outputFields {
	var f outputFields
	if out.Text != nil {
		f |= outputText
	}
	if len(out.Annotations) > 0 {
		f |= outputAnnotations
	}
	if !payloadAbsent(out.Payload) {
		f |= outputPayload
	}
	if out.ToolCall != nil {
		f |= outputToolCall
	}
	if out.Reasoning != nil {
		f |= outputReasoning
	}
	if out.Provider != nil {
		f |= outputProvider
	}
	return f
}
