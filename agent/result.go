package agent

import "github.com/gogol-ai/agents-go/internal/agentimpl"

// Result describes a completed execution. It is returned only after a
// valid final model response has been accepted, or a tool result that the
// Agent's [ToolUseBehavior] made the final output.
//
// Result is not comparable: == and != on Result values do not compile,
// and a Result cannot be a map key. There is no meaningful equality for a
// result, which holds a history, an arbitrary decoded answer, an Agent, and
// guardrail reports. Compare the fields you need, and use [FinalOutputAs] to
// retrieve the typed final answer. Pointers to Result remain comparable.
//
// Application API. Concurrency: immutable as the SDK returns it. The SDK
// never changes a result after returning it, and [Result.NewItems] and
// [Result.History] only read, so concurrent readers need no
// synchronization as long as no goroutine assigns to the exported fields or
// changes what they reference; the caller owns those fields and
// synchronizes its own writes. Zero value: valid and empty; [Result.NewItems]
// and [Result.History] return nil, [FinalOutputAs] fails with
// [ErrFinalOutputType]. A nil *Result is valid for the methods, which
// return nil.
//
// Ownership: a result shares no mutable memory with the Runner, a
// runner.RunState, another result, a Session, or the Run's callbacks, with these
// exceptions, all of which are immutable or read-only by contract: LastAgent
// is the Agent itself (Agents are immutable), and the Info values of
// Guardrails outcomes are the values the guardrails returned, which the
// guardrails' author must not change afterwards (a resumed Run's report
// shares them with the paused runner.RunState too). FinalItem, the report's
// slices, and the history behind the methods belong to the result; copying a
// Result value shares them, and that is safe for reading. FinalOutputValue
// is a fresh value of the declared type that the caller owns; pointers or
// slices inside it are not shared with other callbacks or results.
//
// History returns a deep copy of the complete root execution history,
// including any earlier conversation items and the current user item.
// NewItems returns a deep copy of the items added after the current user
// item, in history order. For a session-backed Run these are the items
// committed after that user item.
type Result = agentimpl.Result

// FinalOutputAs returns r's decoded final value as T: the declared output
// type's value for a structured Agent, or the final text for a text Agent
// (request string). It is a strict type assertion on
// [Result.FinalOutputValue], with no dereferencing or conversion: an
// Agent declared with *S must be read as *S, not S. On a nil r or a
// mismatch, it returns the zero T and an error matching
// [ErrFinalOutputType] (errors.Is). The result is not copied: for a pointer,
// map, or slice T it is the value held by r, shared with r and with every
// other caller reading it, so mutating it changes r.FinalOutputValue.
// FinalOutputAs only reads r and is safe to call concurrently as long as no
// goroutine modifies r.
func FinalOutputAs[T any](r *Result) (T, error) {
	return agentimpl.FinalOutputAs[T](r)
}
