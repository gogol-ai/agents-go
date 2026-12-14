package agentimpl

import (
	"fmt"
	"reflect"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
)

type Result struct {
	_ [0]func()

	// FinalOutput is the accepted final text, exactly as the model returned
	// it. It may be empty. For an Agent with an output type it is the JSON
	// text of the answer. When a tool result ended the Run, it is the text
	// derived from that result as [StopOnFirstTool] describes, or the output
	// of a [ToolsToFinalOutput] function.
	FinalOutput string
	// FinalItem is an independent copy of the history item of the final
	// answer: an assistant item whose Text is FinalOutput, with the
	// provider's item ID and the answer's annotations ([items.Item.Annotations]),
	// such as citations. It is never nil in a successful result. When a
	// tool result ended the Run, the item was recorded by the SDK and has
	// no ID and no annotations.
	FinalItem *items.Item
	// FinalOutputValue is the decoded final answer: a fresh value of the
	// declared type for an Agent with an output type ([WithOutputType]), or
	// FinalOutput (a string) for a text Agent. Read it with [FinalOutputAs].
	//
	// Comparing two decoded values with == or != may panic, depending on
	// their dynamic types.
	FinalOutputValue any
	// AgentID identifies the Agent that produced FinalOutput. After a
	// handoff this is the destination Agent, not the starting one.
	AgentID runinfo.AgentID
	// RunID identifies the Run. A resumed Run reports the ID of the Run that
	// paused (runner.RunState.RunID), and a nested AgentTool execution's
	// result the ID of the Run it belongs to.
	RunID runinfo.RunID
	// Turns is the number of model invocations started by the
	// Run: across every Agent reached through handoffs and every nested
	// AgentTool execution. FinalOutput, AgentID, and LastAgent describe the
	// root execution only.
	Turns int
	// RootTurns is the number of model invocations started in the root
	// execution, including all Agents reached through handoffs. It obeys
	// 0 <= RootTurns <= Turns <= MaxTotalTurns.
	RootTurns int
	// Usage is the token usage of the whole Run: the sum over every model
	// response received in the root execution, by every Agent reached
	// through handoffs, and in every nested AgentTool execution. It is zero
	// when the provider reports no usage. It is the sum of accounted usage:
	// responses without usage or with invalid usage, failed provider calls,
	// and retries inside a provider contribute nothing, so it may be
	// incomplete. It limits a Run only under runner.WithMaxTotalTokens.
	Usage model.Usage
	// Guardrails reports the guardrails of the root execution that passed,
	// or nil when none ran. Nested AgentTool executions add nothing.
	Guardrails *guardrail.Report
	// LastAgent is the Agent that produced FinalOutput: the starting Agent,
	// or the destination of the last handoff. Agents are immutable, so it
	// is safe to reuse, for example to continue the conversation.
	LastAgent *Agent
	// LastResponseID is the provider's ID of the root execution's final
	// model response, or empty when that response had none or when a tool
	// result ended the Run (the provider still expects that batch's
	// results, so the response cannot be continued). Pass it as the
	// next [items.Message]'s PreviousResponseID to continue the conversation on
	// the provider's side. It is set with and without chaining; nested
	// AgentTool responses never appear here.
	LastResponseID string
	// Recovered reports the error the Runner's runner.RecoveryHandler
	// recovered from by producing the final answer (turn exhaustion, a
	// refusal, or a rejected final answer), or is nil when the final answer
	// is the model's or a tool's. It matches the original error's sentinels
	// and concrete types with errors.Is and errors.As but holds no model
	// content: a refusal's text and a rejected answer are not kept, so
	// logging or serializing the result exposes neither.
	Recovered error
	// OutputRetries is the number of times the Runner asked the model to
	// answer again after its final answer was rejected by the Agent's output
	// type (runner.WithInvalidFinalOutputRetries). Zero without retries.
	OutputRetries int

	// history holds the root execution's history at completion; see
	// [Result.NewItems] and [Result.History].
	history *runHistory
}

// runHistory is a completed execution's history and the position of its
// user item. It is the result's own copy ([NewResult]); readers receive
// copies.
type runHistory struct {
	items []items.Item
	input int
}

// NewResult returns res with history attached as the history that
// [Result.History] and [Result.NewItems] read, input being the index of the
// execution's user item in history. Any history res already has is replaced;
// a nil history attaches none, and input is then ignored. The Runner builds
// every Result with it.
//
// NewResult deep-copies history, so the caller keeps ownership of it and
// may change it afterwards. The exported fields of res are adopted as they
// are: FinalOutputValue, FinalItem and LastAgent stay shared with the
// caller. It returns an error matching [ErrInvalid], and no Result, when
// input does not index an item of a non-nil history.
func NewResult(res Result, history []items.Item, input int) (*Result, error) {
	res.history = nil
	if history != nil {
		if input < 0 || input >= len(history) {
			return nil, fmt.Errorf("agents: %w: result input index %d outside a history of %d items", ErrInvalid, input, len(history))
		}
		res.history = &runHistory{items: items.Clone(history), input: input}
	}
	return &res, nil
}

// NewItems returns independent copies of the items the root execution added
// after its user input, in history order: assistant text, reasoning,
// provider items, the user items of corrective retries
// (runner.WithInvalidFinalOutputRetries), tool calls and their results, handoff transfer records,
// and the final assistant item. It excludes the user input, the history the
// Run started from, and the histories of nested AgentTool executions, whose
// calls and results appear here as items of the root execution. For a
// Session-backed Run they are the items committed after the user input.
//
// Each call returns a new deep copy, so call it once and keep the slice. It
// returns nil for a Result the SDK did not produce, a zero one, and a nil
// *Result. Safe for concurrent use with other readers.
func (r *Result) NewItems() []items.Item {
	if r == nil || r.history == nil {
		return nil
	}
	return items.Clone(r.history.items[r.history.input+1:])
}

// History returns independent copies of the root execution's complete
// history at the end of the Run: the history it started from (a Session's
// loaded items or [items.Message.History]), its user item, and [Result.NewItems].
// Set it as the next [items.Message]'s History to continue the conversation
// without a Session. For a Run started with a previous response ID it holds
// only what this Run recorded; the provider's service holds the rest.
//
// The result keeps the Run's history in memory, including inline content
// bytes, for as long as it is referenced. Each call returns a new deep copy,
// which the caller owns: changing it does not change the result, the
// Session, or other copies. It returns nil for a Result the SDK did not
// produce, a zero one, and a nil *Result. Safe for concurrent use with
// other readers.
//
// With runner.WithSessionLimit or runner.WithSessionInputFilter, what the Run
// started from is the history after the limit and the filter, not the
// Session's complete history.
func (r *Result) History() []items.Item {
	if r == nil || r.history == nil {
		return nil
	}
	return items.Clone(r.history.items)
}

func FinalOutputAs[T any](r *Result) (T, error) {
	var zero T
	want := reflect.TypeFor[T]()
	if r == nil {
		return zero, fmt.Errorf("agents: %w: result is nil, want %s", ErrFinalOutputType, want)
	}
	v, ok := r.FinalOutputValue.(T)
	if !ok {
		return zero, fmt.Errorf("agents: %w: final output is %s, want %s",
			ErrFinalOutputType, reflect.TypeOf(r.FinalOutputValue), want)
	}
	return v, nil
}
