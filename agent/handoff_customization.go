package agent

import (
	"context"
	"encoding/json"

	"github.com/gogol-ai/agents-go/internal/agentimpl"
)

// HandoffCallbackInput is what a handoff callback receives when the model
// takes the handoff. ExecutionInfo describes the source execution, and its
// Agent describes the Agent handing off. It is extension API. The callback
// owns the value: Call is a private copy, so modifying it affects neither
// the history nor the model's call, and the value may be retained.
type HandoffCallbackInput = agentimpl.HandoffCallbackInput

// HandoffCallback runs when the model takes a handoff, after the call passes
// validation and before the transfer is recorded. It runs on the Run's
// goroutine with the Run's context, and must return promptly once it is
// cancelled. A returned error or a panic fails the execution with a
// [*HandoffError] (errors.As; its stage is [HandoffStageCallback]) and
// leaves the handoff unrecorded. Cancellation of the Run takes precedence
// over the callback's error. It must be safe for concurrent use when the
// Handoff is shared by concurrent Runs.
type HandoffCallback = agentimpl.HandoffCallback

// HandoffInputData is the history a handoff's destination is about to
// receive. ExecutionInfo describes the source execution, and its Agent describes
// the Agent handing off. It is extension API. History is a private copy that
// the filter owns: it may modify it in place or return it. What the filter
// returns is copied again before use, so keeping or changing the returned
// slice or its items afterwards, from another goroutine for example, does
// not affect the Run.
type HandoffInputData = agentimpl.HandoffInputData

// HandoffInputFilter rewrites the history a handoff's destination receives.
// It runs once per accepted handoff, on the Run's goroutine, after the
// [hooks.Hooks.OnHandoff] hooks and before the destination's first model request.
// Only the returned History is used. It must satisfy the rules for Session
// history: every tool result answers an earlier call in the list, call IDs
// are unique, and every call has a result.
//
// A filter must be safe for concurrent use when its Handoff is shared by
// concurrent Runs, and must return promptly once ctx is cancelled. A returned
// error, a panic, or an invalid history fails the execution with a
// [*HandoffError] whose stage is [HandoffStageInputFilter].
//
// The filter changes only what later model requests carry. The Run's
// recorded history, its result, the items committed to a Session, and stream
// events keep the complete record.
//
// The destination's requests carry the filtered history followed by the items
// produced after the handoff. With response chaining, the first request after
// a filtered handoff sends the filtered history in full, without a previous
// response ID, and chaining resumes from its response; a later filtered
// handoff filters what the model currently sees. Cancellation of the Run's
// context takes precedence over the filter's error.
type HandoffInputFilter = agentimpl.HandoffInputFilter

// WithHandoffCallback runs fn each time the model takes the handoff. A nil
// fn, the option given twice, or a combination with [WithHandoffInputFor] or
// [WithHandoffInputOf] is rejected by [WithHandoffs] with [ErrInvalid].
// fn is shared, not copied, and must be safe for concurrent use by
// concurrent Runs.
func WithHandoffCallback(fn HandoffCallback) HandoffOption {
	return agentimpl.WithHandoffCallback(fn)
}

// WithHandoffInputFor makes the handoff take arguments of type T, with a
// JSON Schema generated from T by [schema.For], and runs fn with the decoded
// value each time the model takes the handoff. Arguments that fail the
// schema or cannot be decoded into T fail the Run with [ErrInvalidHandoff]
// before anything runs. T must be a struct or a pointer to one.
//
// A nil fn, a T without a generated schema (also matching
// [schema.ErrGeneration]), the option given twice, or a combination with
// another callback option is rejected by [WithHandoffs] with
// [ErrInvalid]. Each call receives a freshly decoded args: when T holds
// pointers, maps, or slices they are not shared with other calls or Runs.
// fn must be safe for concurrent use by concurrent Runs.
func WithHandoffInputFor[T any](fn func(ctx context.Context, in HandoffCallbackInput, args T) error) HandoffOption {
	return agentimpl.WithHandoffInputFor[T](fn)
}

// WithHandoffInputOf is like [WithHandoffInputFor] with an explicit JSON
// Schema, whose root must be {"type": "object", ...}. The schema is copied
// and compiled once; the rules are those of [tool.FunctionOf]. An invalid
// schema, or a T that cannot be decoded from a JSON object, is rejected by
// [WithHandoffs] with [ErrInvalid]. The schema is copied when the option
// is created, so the caller may reuse its slice at once. Each call receives
// a freshly decoded args; fn must be safe for concurrent use by concurrent
// Runs.
func WithHandoffInputOf[T any](schema json.RawMessage, fn func(ctx context.Context, in HandoffCallbackInput, args T) error) HandoffOption {
	return agentimpl.WithHandoffInputOf[T](schema, fn)
}

// WithHandoffInputFilter makes the destination of the handoff receive the
// history fn returns instead of the full history; see [HandoffInputFilter].
// A nil fn, or the option given twice, is rejected by [WithHandoffs] with
// [ErrInvalid]. fn is shared, not copied.
func WithHandoffInputFilter(fn HandoffInputFilter) HandoffOption {
	return agentimpl.WithHandoffInputFilter(fn)
}

// RemoveAllTools is a [HandoffInputFilter] that removes tool calls, tool
// results, and provider items from the history, and a reasoning item when
// the item following it is removed. Every other item keeps its order. The
// handoff call and its transfer record are tool items, so the destination
// sees no trace of the handoff. It is stateless and safe for concurrent use.
// The returned History is an independent copy; in.History is not modified.
func RemoveAllTools(ctx context.Context, in HandoffInputData) (HandoffInputData, error) {
	return agentimpl.RemoveAllTools(ctx, in)
}
