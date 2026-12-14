package items

import (
	"bytes"
	"encoding/json"
	"slices"
)

// Kind identifies the role of a conversation Item.
//
// The set of kinds is closed. Applications that switch over it exhaustively
// must handle every kind below; reasoning, refusal, and provider items
// appear only when a provider returns them.
//
// Kind is immutable. The empty Kind is not a supported kind.
type Kind string

// Supported item kinds.
const (
	// ItemUser is input supplied by the application on behalf of the user.
	ItemUser Kind = "user"
	// ItemAssistant is text accepted from a model response.
	ItemAssistant Kind = "assistant"
	// ItemToolCall is a function call requested by the model.
	ItemToolCall Kind = "tool_call"
	// ItemToolResult is the result of executing a function call.
	ItemToolResult Kind = "tool_result"
	// ItemReasoning is reasoning the model produced. It is replayed to the
	// provider and never executed or treated as final output.
	ItemReasoning Kind = "reasoning"
	// ItemRefusal is text with which the model declined to answer, recorded
	// when it accompanies function calls.
	ItemRefusal Kind = "refusal"
	// ItemProvider is work the provider already completed on its side, such
	// as a server-side search. The SDK records and replays it unchanged and
	// never executes or interprets it.
	ItemProvider Kind = "provider"
)

// Item is one entry in the ordered conversation history.
//
// User, assistant, and refusal items use Text (which may be empty); user
// items may also carry Content. Tool call items use ToolCall only; tool
// result items use ToolResult only. Reasoning items use Reasoning only;
// provider items use Provider only. Assistant items may also carry
// Annotations. Any item may carry an ID.
//
// An Item holds a slice, so two items cannot be compared with ==.
//
// Ownership: an Item shares, with every plain copy of it, the memory behind
// ToolCall, ToolResult, Content, Annotations, Reasoning, Provider and the
// byte slices inside them. [Clone] returns items that share nothing with
// the original, nested values included. Where the SDK stores or hands items
// on (Sessions, requests, results, events) it copies them this way, so an
// item an application passes in or receives is the application's to
// modify; the documentation of the receiving API says exactly when the copy
// is made.
//
// Concurrency: not concurrent-safe (plain data; see the package
// documentation). Zero value: an Item with no Kind; [ShapeError] rejects it
// as an unsupported kind, so it is not valid history.
type Item struct {
	Kind Kind
	// ID is the provider's opaque identifier for the output this item was
	// made from, or empty. The SDK preserves it in history, requests, events,
	// and Sessions, and never checks it for uniqueness. It is distinct from
	// [FunctionCall.ID], which correlates a call with its result.
	ID   string
	Text string
	// Content holds the images and files of a user item, or nil. Only user
	// items may carry it. Sessions must store it with the item.
	Content *UserContent
	// Annotations holds the annotations of an assistant item's Text, such
	// as citations, in the order the provider gave them, or nil. Only
	// assistant items may carry it. A Session that does not store it hands
	// back a valid item without its citations.
	Annotations []Annotation

	ToolCall   *FunctionCall
	ToolResult *FunctionResult
	// Reasoning holds the data of an ItemReasoning item.
	Reasoning *Reasoning
	// Provider holds the data of an ItemProvider item.
	Provider *ProviderItem
}

// Reasoning is model reasoning in provider-neutral form.
//
// Summary and Data are shared by plain copies; [CloneReasoning] copies both.
// Concurrency: not concurrent-safe (plain data). The zero value (no summary,
// no provider, no data) is valid, see [ReasoningValid].
//
// The SDK records reasoning, refusal, and provider items in history in
// response order, replays them on later requests whatever provider produced
// them, and stores them in Sessions; it never executes, interprets, or
// validates the contents of reasoning or provider items.
type Reasoning struct {
	// Summary holds zero or more summary texts suitable for display.
	Summary []string
	// Provider names the owner of Data, for example "openai". It is empty
	// exactly when Data is empty.
	Provider string
	// Data is an opaque provider payload, for example encrypted reasoning
	// content, that the provider needs back on later requests. When
	// present it must be valid JSON.
	Data json.RawMessage
}

// ProviderItem records work a provider completed on its side that needs no
// action from the application, such as a hosted search and its results.
//
// Classifying an output as a ProviderItem is the provider's responsibility:
// an action that needs the application (for example a computer action or an
// approval request) must be returned under a kind the SDK does not define, so
// that the Run rejects it. The SDK cannot detect a misclassified action.
//
// Data is shared by plain copies; [CloneProviderItem] copies it.
// Concurrency: not concurrent-safe (plain data). The zero value is not
// valid, see [ProviderItemValid].
type ProviderItem struct {
	// Provider names the provider, for example "openai". Required.
	Provider string
	// Type is the provider-specific item type, for example
	// "web_search_call". Required.
	Type string
	// Data is the provider's item as a JSON object. Required.
	Data json.RawMessage
}

// FunctionResult is the outcome of a function call, correlated by CallID.
//
// Content is shared by plain copies; [CloneResult] copies it with its parts
// and their data. Concurrency: not concurrent-safe (plain data). The zero
// value has no CallID, so an item that carries it fails [ShapeError].
type FunctionResult struct {
	// CallID is the ID of the originating FunctionCall.
	CallID string
	// Output is the JSON-serialized handler result, or a generic error
	// message when IsError is true.
	Output string
	// IsError reports that the handler failed and Output describes the
	// failure (when the Runner's runner.ToolErrorPolicy returns the failure
	// to the model).
	IsError bool
	// Content holds the images and files the tool returned next to its text
	// (tool.Content), or nil. It is never set on an error result. Sessions
	// must store it with the item.
	Content *UserContent
}

// ShapeError returns why it does not have exactly the fields its kind
// requires, or "" if it does. The reason never includes item content.
//
// It only reads it and keeps no reference to it; nil pointer fields count
// as absent, so every Item value, including the zero Item (reported as an
// unsupported kind), is accepted as an argument. It is safe for concurrent
// use.
func ShapeError(it Item) string {
	ok := false
	switch it.Kind {
	case ItemUser:
		ok = it.ToolCall == nil && it.ToolResult == nil && it.Reasoning == nil && it.Provider == nil
		if ok && it.Content != nil {
			if len(it.Content.Parts) == 0 {
				return "user item has content without parts"
			}
			if reason := PartsError(it.Content.Parts); reason != "" {
				return "user item " + reason
			}
		}
	case ItemAssistant, ItemRefusal:
		ok = it.ToolCall == nil && it.ToolResult == nil && it.Reasoning == nil && it.Provider == nil
	case ItemToolCall:
		ok = it.Text == "" && it.ToolResult == nil && it.Reasoning == nil && it.Provider == nil &&
			it.ToolCall != nil && it.ToolCall.ID != "" && it.ToolCall.Name != "" &&
			(it.ToolCall.Native == nil || NativeCallValid(*it.ToolCall.Native))
	case ItemToolResult:
		ok = it.Text == "" && it.ToolCall == nil && it.Reasoning == nil && it.Provider == nil &&
			it.ToolResult != nil && it.ToolResult.CallID != ""
		if ok && it.ToolResult.Content != nil {
			if it.ToolResult.IsError {
				return "tool result item has content on an error result"
			}
			if reason := ResultContentError(it.ToolResult.Content); reason != "" {
				return "tool result item " + reason
			}
		}
	case ItemReasoning:
		ok = it.Text == "" && it.ToolCall == nil && it.ToolResult == nil && it.Provider == nil &&
			it.Reasoning != nil && ReasoningValid(*it.Reasoning)
	case ItemProvider:
		ok = it.Text == "" && it.ToolCall == nil && it.ToolResult == nil && it.Reasoning == nil &&
			it.Provider != nil && ProviderItemValid(*it.Provider)
	default:
		return "unsupported item kind"
	}
	if ok && it.Kind != ItemUser && it.Content != nil {
		ok = false
	}
	if ok && len(it.Annotations) > 0 {
		if it.Kind != ItemAssistant {
			ok = false
		} else if reason := AnnotationsError(it.Text, it.Annotations); reason != "" {
			return "assistant item: " + reason
		}
	}
	if !ok {
		return string(it.Kind) + " item has missing or unrelated fields"
	}
	return ""
}

// ReasoningValid reports whether r has a provider name exactly when it has
// data, and valid JSON data when present. The zero Reasoning is valid.
func ReasoningValid(r Reasoning) bool {
	if len(r.Data) == 0 {
		return r.Provider == ""
	}
	return r.Provider != "" && json.Valid(r.Data)
}

// ProviderItemValid reports whether p has a provider name, a type, and a
// JSON object as data.
func ProviderItemValid(p ProviderItem) bool {
	return p.Provider != "" && p.Type != "" && IsJSONObject(p.Data)
}

// IsJSONObject reports whether b is valid JSON whose top-level value is an
// object. Surrounding white space is allowed; nil and empty b are not an
// object. It does not modify or keep b.
func IsJSONObject(b []byte) bool {
	t := bytes.TrimSpace(b)
	return len(t) > 0 && t[0] == '{' && json.Valid(t)
}

// Clone returns a deep, independent copy of list, so that a
// provider mutating the slice, its pointers, or argument bytes cannot affect
// run state.
//
// Everything reachable from the items is copied: ToolCall with its
// arguments and native call data, ToolResult with its content parts and their
// data, Content, Annotations, Reasoning with its summary and data, and
// Provider data. The result is never nil and has the length of list, so
// Clone(nil) is an empty non-nil slice; list is not modified. Empty but
// non-nil byte slices stay non-nil. Clone is safe for concurrent use as long
// as nobody modifies list meanwhile.
func Clone(list []Item) []Item {
	out := make([]Item, len(list))
	for i, it := range list {
		if it.ToolCall != nil {
			c := CloneCall(*it.ToolCall)
			it.ToolCall = &c
		}
		if it.ToolResult != nil {
			r := CloneResult(*it.ToolResult)
			it.ToolResult = &r
		}
		it.Content = CloneUserContent(it.Content)
		it.Annotations = CloneAnnotations(it.Annotations)
		it.Reasoning = CloneReasoning(it.Reasoning)
		it.Provider = CloneProviderItem(it.Provider)
		out[i] = it
	}
	return out
}

// CloneUserContent returns an independent copy of c, including part data,
// or nil when c is nil. It does not modify c.
func CloneUserContent(c *UserContent) *UserContent {
	if c == nil {
		return nil
	}
	return &UserContent{Parts: CloneParts(c.Parts)}
}

// CloneReasoning returns an independent copy of r, including its summary
// and data, or nil when r is nil.
func CloneReasoning(r *Reasoning) *Reasoning {
	if r == nil {
		return nil
	}
	c := *r
	c.Summary = slices.Clone(r.Summary)
	c.Data = bytes.Clone(r.Data)
	return &c
}

// CloneProviderItem returns an independent copy of p, including its data, or
// nil when p is nil.
func CloneProviderItem(p *ProviderItem) *ProviderItem {
	if p == nil {
		return nil
	}
	c := *p
	c.Data = bytes.Clone(p.Data)
	return &c
}
