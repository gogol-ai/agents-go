package runner

import (
	"errors"

	"github.com/gogol-ai/agents-go/model"
)

// UsageFromError returns the token usage of a failed Run: the sum over every
// model response the Run received before it failed, counted like
// [agent.Result.Usage] (every Agent reached by handoff and every nested
// AgentTool execution included). It reports false when err carries no
// usage: err is nil, or the Run failed before it started (invalid
// arguments, a cancelled context, a Runner or Agent that cannot run) or
// before it received its first model response, a rejection by an input
// guardrail that ran first, for instance.
//
// It finds the usage in the errors the Runner returns from every Run,
// Resume, and RunStream.Result call, wrapped or not. When the chain holds
// several, the outermost one wins: the Run that returned the error, not an
// independent Run whose error a tool handler wrapped. A paused Run's
// [*InterruptedError] reports the usage so far, which the resumed Run
// continues; a [*SessionCommitError] reports its Result's usage. Usage is
// what the provider reported: a response that failed or was cut off reports
// whatever it did, often nothing, so the usage may be incomplete. The
// boolean reports that the Run received a model response (for a resumed
// Run, that the state had consumed a turn), not that any response reported
// usage: it can be true with zero usage.
//
// UsageFromError only reads err and is safe for concurrent use. A nil err,
// and an error that is not from a Run, give the zero Usage and false.
func UsageFromError(err error) (model.Usage, bool) {
	var c usageCarrier
	if errors.As(err, &c) {
		return c.runUsage()
	}
	return model.Usage{}, false
}

// usageCarrier is implemented by the errors that hold a Run's usage.
// UsageFromError reads the outermost one in the chain, which belongs to the
// Run that returned the error, not to an independent Run whose error a tool
// handler wrapped.
type usageCarrier interface {
	runUsage() (model.Usage, bool)
}

func (e *InterruptedError) runUsage() (model.Usage, bool) {
	if e.State == nil {
		return model.Usage{}, false
	}
	return e.State.cp.Usage.usage(), true
}

func (e *SessionCommitError) runUsage() (model.Usage, bool) {
	if e.Result == nil {
		return model.Usage{}, false
	}
	return e.Result.Usage, true
}

// runUsageError attaches a failed Run's usage to its error. It is
// transparent: the message is the cause's, and errors.Is and errors.As see
// through it. It is added to every error of the Run except its own
// *InterruptedError, so callers that match that type directly still can.
type runUsageError struct {
	err   error
	usage model.Usage
	// known is false for a Run that received no model response: it spent
	// nothing, and an inner Run's usage in the cause is not its own.
	known bool
}

func (e *runUsageError) Error() string                 { return e.err.Error() }
func (e *runUsageError) Unwrap() error                 { return e.err }
func (e *runUsageError) runUsage() (model.Usage, bool) { return e.usage, e.known }

// noRunUsage marks err as the error of a Run that spent nothing, so that the
// usage of an independent Run inside its cause is not taken for the Run's.
func noRunUsage(err error) error {
	return &runUsageError{err: err}
}

// withRunUsage returns err carrying the usage the Run's budget has counted.
// Only the Run's own *InterruptedError, which a pause returns itself, is left
// as it is; any other error, even one that wraps another Run's error, gets
// this Run's usage.
func withRunUsage(err error, state *runState) error {
	if err == nil || state.budget == nil {
		return err
	}
	if _, ok := err.(*InterruptedError); ok {
		return err
	}
	// A Run with no model response reports none, and still answers for its
	// error so that no inner Run's usage speaks for it.
	return &runUsageError{err: err, usage: state.budget.usage, known: state.budget.receivedResponse}
}
