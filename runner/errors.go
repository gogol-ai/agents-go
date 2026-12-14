package runner

import (
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// Sentinel errors returned by the SDK. Returned errors wrap these values, so
// callers should compare with [errors.Is] rather than ==.
//
// Error messages produced by the SDK never include user input, agent
// instructions, or model output text. Errors returned by a [model.Provider]
// are wrapped unchanged; their messages are the provider's responsibility.
var (

	// ErrInvalidConfig reports an invalid Runner configuration or Run
	// call, such as a missing model.Provider, a non-positive turn limit, a
	// zero-value Runner, or a nil context.
	ErrInvalidConfig = errors.New("invalid runner configuration")

	// ErrInvalidInput reports an invalid [items.Message] passed to a Run, such as
	// a [items.ContentPart] without a source. The message names the part by index
	// and never includes its content, URL, file ID, or filename.
	ErrInvalidInput = errors.New("invalid input")

	// ErrUnsupportedHostedTool reports that an Agent reachable from a Run's
	// starting Agent declares a [model.HostedTool] that the provider serving the
	// Agent's model does not support (see [model.HostedToolProvider]). The Run fails before any model
	// call. The Agent itself is valid and may run with another provider.
	ErrUnsupportedHostedTool = errors.New("unsupported hosted tool")

	// ErrUnsupportedToolContent reports that an Agent reachable from a Run's
	// starting Agent has a tool that returns [tool.Content] and the provider
	// serving the Agent's model cannot send tool result content (see
	// [tool.ResultContentProvider]). The Run fails before any model call. The
	// Agent itself is valid and may run with another provider.
	ErrUnsupportedToolContent = errors.New("unsupported tool content")

	// ErrMaxTurnsExceeded reports root-local turn exhaustion. Total and
	// child-local turn errors also match it via errors.Is.
	ErrMaxTurnsExceeded = errors.New("maximum turns exceeded")
	// ErrTotalTurnsExceeded identifies exhaustion of the shared Run tree limit.
	// It always fails the root Run, regardless of tool failure policy.
	ErrTotalTurnsExceeded = fmt.Errorf("total turns exceeded: %w", ErrMaxTurnsExceeded)
	// ErrAgentToolMaxTurnsExceeded identifies a child's local limit. It is an
	// AgentTool failure; by default it becomes a generic tool error result.
	ErrAgentToolMaxTurnsExceeded = fmt.Errorf("agent tool maximum turns exceeded: %w", ErrMaxTurnsExceeded)

	// ErrInvalidStep reports an invalid or currently unsupported internal
	// execution transition, including a turn that tries to record a history
	// item of an unsupported kind. It indicates an SDK-internal fault, not
	// bad caller input or a malformed model response.
	ErrInvalidStep = errors.New("invalid execution step")

	// ErrAgentToolFailed reports that the nested execution of an [agent.AgentTool]
	// failed, for example because of an invalid nested model response, a
	// provider error, or a nested tool failure. It wraps the nested cause,
	// which stays inspectable with [errors.Is] and [errors.As], and is
	// handled by the Runner's [ToolErrorPolicy] like a tool handler error.
	ErrAgentToolFailed = errors.New("agent tool failed")

	// ErrAgentToolDepthExceeded reports that an AgentTool invocation would
	// nest deeper than the Runner's MaxAgentToolDepth. It always fails the
	// root Run, whatever the [ToolErrorPolicy].
	ErrAgentToolDepthExceeded = errors.New("agent tool depth exceeded")

	// ErrDurationExceeded reports that a Run reached its execution time
	// limit ([WithMaxDuration]). The error also matches
	// [context.DeadlineExceeded], because the Run's context was cancelled.
	ErrDurationExceeded = errors.New("run duration exceeded")
	// ErrModelAttemptsExceeded reports that a Run reached its limit of
	// provider calls ([WithMaxModelAttempts]), retries included. It always
	// fails the Run, a nested AgentTool execution's included, and is not a
	// turn limit: [WithRecoveryHandler] does not handle it.
	ErrModelAttemptsExceeded = errors.New("model attempts exceeded")
	// ErrTokenBudgetExceeded reports that a provider call was refused by the
	// Run's token limit ([WithMaxTotalTokens], [OverrideMaxTotalTokens]):
	// the Run's accounted usage had reached the limit, or a response's usage
	// was not reported or was invalid, so the limit could not be enforced.
	// Once raised it always fails the Run, a nested AgentTool execution's
	// included, and is not a turn limit: [WithRecoveryHandler] does not
	// handle it. The error carries the Run's usage ([UsageFromError]).
	ErrTokenBudgetExceeded = errors.New("token budget exceeded")
	// ErrResumeClaimRejected reports that the claim function of a resume
	// ([WithResumeClaim]) returned an error or panicked: nothing of the
	// paused batch ran and the state value was not consumed. The error
	// wraps the claim function's error and carries the Run's usage
	// ([UsageFromError]).
	ErrResumeClaimRejected = errors.New("resume claim rejected")

	// ErrToolCallBudgetExceeded reports that accepting a model response's tool
	// calls would exceed the root Run's total tool invocation budget
	// (MaxToolCalls), counted across all nested executions. It wraps
	// [tool.ErrLimitExceeded] and always fails the root Run.
	ErrToolCallBudgetExceeded = fmt.Errorf("tool call budget exceeded: %w", tool.ErrLimitExceeded)
)

// ErrModelRefusal reports that the model declined to answer: a response
// without function calls whose final message is a refusal. It is always
// delivered as a [*RefusalError], which carries the refusal text. Nothing
// from the refusal turn is recorded or committed to a Session. A handler
// registered with [WithRecoveryHandler] can turn the root execution's
// refusal into a final output. In a nested AgentTool execution it is an
// ordinary nested failure handled by the [ToolErrorPolicy].
var ErrModelRefusal = errors.New("model refused to answer")

// RefusalError is the error of a Run whose model refused to answer. It
// matches [ErrModelRefusal] with [errors.Is]. Its message never contains the
// refusal text; read Refusal with [errors.As].
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type RefusalError struct {
	// Refusal is the text with which the model declined to answer.
	Refusal string
}

// Error implements error. The message is fixed and never includes the
// refusal text.
func (e *RefusalError) Error() string { return "agents: " + ErrModelRefusal.Error() }

// Unwrap returns [ErrModelRefusal].
func (e *RefusalError) Unwrap() error { return ErrModelRefusal }

// Session errors. They never wrap, and are never wrapped by, the provider,
// tool, execution-budget, or turn sentinels above, so storage failures stay
// distinguishable from execution failures.
var (
	// ErrSessionLoad reports that a Session-backed Run could not load its
	// history. The Session's own error stays inspectable with [errors.Is] and
	// [errors.As]. The model is never invoked after a load failure.
	ErrSessionLoad = errors.New("session load failed")

	// ErrSessionCommit reports that a Session-backed Run completed but its new
	// items could not be persisted. It is always delivered as a
	// [*SessionCommitError], which carries the unpersisted result and items.
	ErrSessionCommit = errors.New("session commit failed")
)

// SessionCommitError is returned by a Session-backed Run or Resume
// ([WithSession]) when the Run completed successfully but persisting its
// items failed. The Run is not reported as successful: the call returns a
// nil *agent.Result together
// with this error.
//
// It matches [ErrSessionCommit] and its cause with [errors.Is]. The cause is
// an error matching [session.ErrConflict] for a concurrent writer, the
// context's error for cancellation, or the Session's storage error. The SDK
// never retries; the application may reload the Session and append Items
// itself, use Result without persisting it, or discard both.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. Result is the Run's own result, shared; Items is a copy that belongs to the caller. A nil
// pointer is not a valid error value.
type SessionCommitError struct {
	// Result is the completed Run's result, which was not persisted.
	Result *agent.Result
	// Items is an independent copy of the items that were not persisted:
	// the user input followed by every item the root execution produced.
	Items []items.Item
	// Err is the cause of the failure.
	Err error
}

// Error implements error. The message never includes item text.
func (e *SessionCommitError) Error() string {
	return "agents: " + ErrSessionCommit.Error() + errfmt.CauseSuffix(e.Err, "")
}

// Unwrap returns [ErrSessionCommit] and the cause.
func (e *SessionCommitError) Unwrap() []error {
	return errfmt.WithCause(ErrSessionCommit, e.Err)
}

// ErrSessionInputFilter reports a [SessionInputFilter] that returned an
// error, panicked, or returned a history that breaks the Session history
// rules. The concrete error is a [*SessionInputFilterError]. It fails the
// Run before its first model call (in a stream, as the only event) and
// nothing is written to the Session. It
// never matches [session.ErrInvalidHistory], which reports a corrupt store.
var ErrSessionInputFilter = errors.New("session input filter failed")

// SessionInputFilterError reports a failed [SessionInputFilter]. It matches
// [ErrSessionInputFilter] and the error the filter returned. It never
// includes item content or a recovered panic's value; an invalid item is
// identified by its index in the returned history.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type SessionInputFilterError struct {
	// Err is the error the filter returned or the reason its result is
	// invalid, or nil after a recovered panic.
	Err error
}

// Error implements error.
func (e *SessionInputFilterError) Error() string {
	return "agents: " + ErrSessionInputFilter.Error() + errfmt.CauseSuffix(e.Err, "function panicked")
}

// Unwrap returns [ErrSessionInputFilter] and the cause.
func (e *SessionInputFilterError) Unwrap() []error {
	return errfmt.WithCause(ErrSessionInputFilter, e.Err)
}

// ErrIsEnabledFailed reports an [tool.IsEnabledFunc] that returned an error or
// panicked. The concrete error is an [*IsEnabledError]. It fails the
// execution before its turn is charged; in a nested AgentTool execution it
// is an ordinary nested failure handled by the [ToolErrorPolicy].
var ErrIsEnabledFailed = errors.New("is-enabled function failed")

// IsEnabledError reports an [tool.IsEnabledFunc] that returned an error or
// panicked. It matches [ErrIsEnabledFailed] and the returned error. A
// recovered panic's value is never included.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type IsEnabledError struct {
	// AgentID identifies the Agent whose request was being prepared.
	AgentID runinfo.AgentID
	// Name is the model-visible name of the operation the function decides.
	Name string
	// Err is the error the function returned, or nil after a recovered
	// panic.
	Err error
}

// Error implements error.
func (e *IsEnabledError) Error() string {
	msg := fmt.Sprintf("agents: %s: agent %q, operation %q", ErrIsEnabledFailed,
		errfmt.Truncate(string(e.AgentID), errfmt.MaxKindInError), errfmt.Truncate(e.Name, errfmt.MaxKindInError))
	return msg + errfmt.CauseSuffix(e.Err, "function panicked")
}

// Unwrap returns [ErrIsEnabledFailed] and the cause.
func (e *IsEnabledError) Unwrap() []error {
	return errfmt.WithCause(ErrIsEnabledFailed, e.Err)
}
