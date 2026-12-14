package runner

import (
	"bytes"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// InterruptedError is returned by a Run that paused before a tool batch
// because calls in it need approval; it matches [ErrInterrupted]. No call of
// the batch has run. Decide every pending call on State, then continue with
// [Runner.Resume] (or its streaming and Session variants).
//
// The error holds the Run's whole history, including user content, in State.
//
// Application API. Matching: errors.Is(err, [ErrInterrupted]) is true, and
// errors.As finds an *InterruptedError through any wrapping the Runner or the
// application added; the Runner returns the *InterruptedError itself, not
// wrapped, from the Run that paused. The error holds no resource and needs
// no release. Concurrency: not concurrent-safe, because it exposes the
// mutable State; the SDK does not modify it after returning it. Zero value:
// a zero InterruptedError is a valid error value with no State and no
// pending calls; it cannot be resumed (a nil State fails with
// [ErrInvalidRunState]). It is single-use only in the sense that its State
// is: see [RunState].
type InterruptedError struct {
	// State is the paused Run. It is owned by the caller from the moment the
	// Run returns, shared with nothing else (including Pending), and is not
	// safe for concurrent use. Resuming consumes it.
	State *RunState
	// Pending lists the calls that need a decision, in call order. It is an
	// independent copy of what [RunState.Pending] returns at the pause: the
	// slice and every ApprovalRequest's Arguments belong to the caller and
	// share no memory with State or with the events of a streaming Run.
	Pending []tool.ApprovalRequest
}

// Error implements error. The message never includes arguments.
func (e *InterruptedError) Error() string {
	return fmt.Sprintf("agents: %s: %d tool call(s) await a decision", ErrInterrupted, len(e.Pending))
}

// GoString returns the message for the %#v verb, so formatting the error
// does not print the pending calls and their arguments.
func (e *InterruptedError) GoString() string { return e.Error() }

// Unwrap returns [ErrInterrupted].
func (e *InterruptedError) Unwrap() error { return ErrInterrupted }

// decision is the answer to one pending call.
type decision struct {
	approved bool
	reason   string
}

// callStatus is what a paused call waits for, or how the paused Run already
// answered it.
type callStatus uint8

const (
	// callReady runs on resume without a decision.
	callReady callStatus = iota
	// callNeedsApproval waits for Approve or Reject.
	callNeedsApproval
	// callUnresolved names a tool the request did not offer, kept under
	// NotFound: ReturnErrorToModel: it is answered with the not-found result.
	callUnresolved
	// callRejected had its arguments rejected under
	// Arguments: ReturnErrorToModel: it is answered with its rejection output. A
	// resume keeps the answer instead of validating again, so a call charged
	// and decided before the pause is decided the same way after it.
	callRejected
)

// pendingCall is one call of a paused batch.
type pendingCall struct {
	call     items.FunctionCall
	toolType tool.Type
	status   callStatus
	// decision is the application's answer; only a callNeedsApproval call
	// has one, and only once it is decided.
	decision *decision
	// rejection is the error output of a callRejected call.
	rejection string
}

// pendingBatch is the validated and charged tool batch a Run paused before:
// the response's calls with their status, and the items to record with
// them, which the paused history does not contain yet.
type pendingBatch struct {
	calls      []pendingCall
	items      []items.Item
	responseID string
	// source is the RunState this batch was restored from; release hands
	// it back when the resume fails before anything of the batch ran.
	source *RunState
}

// functionCalls returns the batch's calls in order.
func (p *pendingBatch) functionCalls() []items.FunctionCall {
	out := make([]items.FunctionCall, len(p.calls))
	for i, c := range p.calls {
		out[i] = c.call
	}
	return out
}

// clone returns an independent copy of the batch restored from source.
func (p *pendingBatch) clone(source *RunState) *pendingBatch {
	out := &pendingBatch{calls: make([]pendingCall, len(p.calls)), items: items.Clone(p.items), responseID: p.responseID, source: source}
	for i, c := range p.calls {
		c.call = items.CloneCall(c.call)
		if c.decision != nil {
			d := *c.decision
			c.decision = &d
		}
		out.calls[i] = c
	}
	return out
}

// release marks the RunState the batch came from as not consumed, so the
// caller can resume it again. Only for failures before the batch's first
// guardrail, hook, or handler: restore copied everything, so the state is
// unchanged.
func (p *pendingBatch) release() {
	if p != nil && p.source != nil {
		p.source.consumed = false
	}
}

// sessionInfo is what a Session-backed Run needs to commit after a resume:
// the index of the first item to persist and the version it loaded.
type sessionInfo struct {
	base    int
	version session.Version
	// digest identifies the history the Run loaded, so a resume can tell
	// that it is given the same Session. Always set.
	digest string
}

// registryRecord is one accepted tool call ID of the Run.
type registryRecord struct {
	id        string
	name      string
	arguments []byte
	completed bool
}

// RunState is a Run paused before a tool batch that needs approval: the
// history, the counters spent, and the pending calls with their decisions.
// It holds no configuration; the Runner, its limits and hooks, and the
// Agents come from the caller that resumes it ([Runner.Resume]).
//
// A RunState serializes to JSON ([RunState.MarshalJSON]) and loads with
// strict validation ([RunState.UnmarshalJSON]), so a Run can continue in
// another process. It is trusted input: it carries the approvals, so anyone
// who can change it can approve a call, and the SDK does not sign it. Keep
// states where only your service can write them. It holds the Run's full
// history, with the sensitivity of [agent.Result.History], and its content is
// the content of the Run: do not log it. Printing a state with fmt, as a
// value or a pointer, shows a summary without content, and so does passing a
// *RunState to a [log/slog] logger; a RunState value given to the slog JSON
// handler logs as an empty object. MarshalJSON writes everything. The
// summary holds only when the state itself is printed or logged: a struct,
// map, or slice that contains a *RunState and is logged through
// encoding/json, such as a [slog.JSONHandler] attribute holding a struct,
// calls MarshalJSON and writes the whole state. Log the state or its String,
// never a value that holds one, and never a serialized state.
//
// A state is not bound to a user or a Session. A Resume with [WithSession]
// appends to whatever Session it is given, conditioned on the version the
// original Run loaded, and two Sessions can have the same version, so the
// application must pair a state with its own user's Session, and must
// store and look up states by an identifier that the user cannot choose.
// Approval policies are evaluated when the batch pauses and not again: a
// policy added or changed before the resume does not apply to that batch.
//
// Resuming consumes the value; resuming it again fails with
// [ErrInvalidRunState]. Two copies decoded from the same JSON are
// independent, and the SDK cannot stop both from resuming: delete a stored
// state when you resume it.
//
// Application API. Concurrency: not concurrent-safe; every method, the
// decisions included, needs external synchronization, and so does a state
// that is being resumed. Lifecycle: single-use, the state of a paused Run
// is consumed by one successful Resume; it holds no resource that needs
// releasing. Zero value: a zero RunState is valid to hold, print, and
// marshal, but it describes no paused Run: it has no pending calls, Approve
// and Reject fail with [ErrInvalidRunState], and Resume rejects it with the
// same error. Do not copy a RunState by value to make a second state: the
// copy shares its decisions with the original; decode a second one from
// JSON instead. Ownership: a state shares no memory with the Runner, the
// Agents, the [InterruptedError.Pending] slice, or the events of a stream,
// except the Info values of the guardrails that passed before the pause,
// which are the values the guardrails returned and are shared with the
// [agent.Result.Guardrails] of the same Run, and of a resumed one, by
// reference (treat them as read-only);
// [RunState.UnmarshalJSON] copies its input and [RunState.MarshalJSON]
// returns a new slice.
type RunState struct {
	consumed bool

	cp checkpoint

	items []items.Item

	registry []registryRecord

	chained   bool
	chainID   string
	chainBase int

	viewed     bool
	viewPrefix []items.Item
	viewFrom   int

	inputOutcomes  []guardrail.Outcome
	outputOutcomes []guardrail.Outcome

	pending pendingBatch
	session *sessionInfo
}

// checkpoint is the plain data of a paused Run: its identity, position, and
// budget counters. It is copied between the running and the paused state
// as one value and is written to JSON as it is, inline in the state's
// document.
type checkpoint struct {
	// RunID and PauseID are the Run's ID and this pause's ID; both are set
	// in every valid paused state.
	RunID   runinfo.RunID `json:"run_id"`
	PauseID string        `json:"pause_id"`
	// Agent is the name of the current Agent, and ToolsUsed, sorted, the
	// names of the Agents that already ran a tool batch.
	Agent     string   `json:"agent"`
	ToolsUsed []string `json:"tools_used,omitempty"`
	// InputIndex is the position of the Run's user item in the history.
	InputIndex int `json:"input_index"`

	Turn      int `json:"turn"`
	Turns     int `json:"turns"`
	ToolCalls int `json:"tool_calls"`
	// OutputRetries counts the corrective re-prompts made so far.
	OutputRetries int `json:"output_retries,omitempty"`
	// Elapsed is the execution time the Run has spent.
	Elapsed time.Duration `json:"elapsed_ns,omitempty"`
	// ModelAttempts counts the provider calls of the Run so far.
	ModelAttempts int         `json:"model_attempts,omitempty"`
	Usage         usageCounts `json:"usage"`
	// Unaccounted reports that a response's usage could not be accounted.
	Unaccounted bool `json:"usage_unaccounted,omitempty"`
}

// usageCounts is a [model.Usage] in the form a state stores it.
type usageCounts struct {
	Input     int64 `json:"input_tokens"`
	Output    int64 `json:"output_tokens"`
	Total     int64 `json:"total_tokens"`
	Cached    int64 `json:"cached_input_tokens"`
	Reasoning int64 `json:"reasoning_tokens"`
}

func countsOf(u model.Usage) usageCounts {
	return usageCounts{Input: u.InputTokens, Output: u.OutputTokens, Total: u.TotalTokens, Cached: u.CachedInputTokens, Reasoning: u.ReasoningTokens}
}

func (u usageCounts) usage() model.Usage {
	return model.Usage{InputTokens: u.Input, OutputTokens: u.Output, TotalTokens: u.Total, CachedInputTokens: u.Cached, ReasoningTokens: u.Reasoning}
}

// RunID returns the ID of the paused Run, which the resumed Run keeps. It is
// empty for a nil or zero state.
func (s *RunState) RunID() runinfo.RunID {
	if s == nil {
		return ""
	}
	return s.cp.RunID
}

// PauseID returns the ID of this pause: new for every pause and shared by
// every copy of the state, serialized ones included. An application that
// stores states claims a state by it before resuming (see
// [WithResumeClaim]). It is empty for a nil or zero state.
func (s *RunState) PauseID() string {
	if s == nil {
		return ""
	}
	return s.cp.PauseID
}

// Pending returns independent copies of the calls that need a decision and
// have none yet, in call order: the slice and each request's Arguments are
// the caller's to change, without effect on the state. It returns nil for a
// nil or zero state and when every call is decided. It does not consume the
// state and may be called on a consumed one.
func (s *RunState) Pending() []tool.ApprovalRequest {
	if s == nil {
		return nil
	}
	var out []tool.ApprovalRequest
	for _, c := range s.pending.calls {
		if c.status == callNeedsApproval && c.decision == nil {
			out = append(out, tool.CloneApprovalRequest(tool.ApprovalRequest{CallID: c.call.ID, Tool: c.call.Name, ToolType: c.toolType, Arguments: c.call.Arguments}))
		}
	}
	return out
}

// Approve lets the pending call run when the Run resumes. It fails with an
// error matching [ErrInvalidRunState] for a nil state, a consumed state, and
// a call that is not waiting for approval, including any call of a zero
// state. Deciding a call again replaces its decision.
func (s *RunState) Approve(callID string) error { return s.decide(callID, decision{approved: true}) }

// Reject stops the pending call from running when the Run resumes. The
// model receives an error result carrying reason, or a fixed generic message
// when reason is empty: reason is model-visible, so do not put secrets in it.
// Errors are as for [RunState.Approve]. The reason is copied.
func (s *RunState) Reject(callID, reason string) error {
	return s.decide(callID, decision{reason: reason})
}

func (s *RunState) decide(callID string, d decision) error {
	if s == nil || s.consumed {
		return fmt.Errorf("agents: %w: the state is nil or was already resumed", ErrInvalidRunState)
	}
	for i, c := range s.pending.calls {
		if c.call.ID == callID && c.status == callNeedsApproval {
			s.pending.calls[i].decision = &d
			return nil
		}
	}
	return fmt.Errorf("agents: %w: call %q is not waiting for approval", ErrInvalidRunState, errfmt.Truncate(callID, errfmt.MaxKindInError))
}

// undecided reports the first pending call without a decision.
func (s *RunState) undecided() (string, bool) {
	for _, c := range s.pending.calls {
		if c.status == callNeedsApproval && c.decision == nil {
			return c.call.ID, true
		}
	}
	return "", false
}

// interrupt builds the interruption for a paused execution: the batch is
// validated and charged into prepared, the calls need approval where needs
// says so, and nothing of the batch is in the history yet.
func (s *runState) interrupt(step stepResult, prepared []preparedCall, needs []bool) *InterruptedError {
	st := &RunState{
		cp: checkpoint{
			RunID:         s.runID,
			PauseID:       newRandomID(),
			Agent:         s.current.Name(),
			InputIndex:    s.inputIndex,
			Turn:          s.turn,
			Turns:         s.budget.turns,
			ToolCalls:     s.budget.toolCalls,
			OutputRetries: s.outputRetries,
			Elapsed:       s.budget.elapsedNow(),
			ModelAttempts: s.budget.attempts,
			Usage:         countsOf(s.budget.usage),
			Unaccounted:   s.budget.unaccounted,
		},
		items:      items.Clone(s.items),
		chained:    s.chained,
		chainID:    s.chainID,
		chainBase:  s.chainBase,
		viewed:     s.viewed,
		viewPrefix: items.Clone(s.viewPrefix),
		viewFrom:   s.viewFrom,

		inputOutcomes:  slices.Clone(s.inputOutcomes),
		outputOutcomes: slices.Clone(s.outputOutcomes),
		pending: pendingBatch{
			calls:      make([]pendingCall, len(prepared)),
			items:      items.Clone(step.items),
			responseID: step.responseID,
		},
	}
	for i, p := range prepared {
		c := pendingCall{call: items.CloneCall(p.call), toolType: p.toolType()}
		switch {
		case p.unresolved:
			c.status = callUnresolved
		case p.rejection != "":
			c.status, c.rejection = callRejected, p.rejection
		case needs[i]:
			c.status = callNeedsApproval
		}
		st.pending.calls[i] = c
	}
	for a := range s.toolsUsed {
		st.cp.ToolsUsed = append(st.cp.ToolsUsed, a.Name())
	}
	slices.Sort(st.cp.ToolsUsed)
	for id, rec := range s.invocations {
		st.registry = append(st.registry, registryRecord{id: id, name: rec.name, arguments: bytes.Clone(rec.arguments), completed: rec.completed})
	}
	slices.SortFunc(st.registry, func(a, b registryRecord) int { return strings.Compare(a.id, b.id) })
	return &InterruptedError{State: st, Pending: st.Pending()}
}
