package runner

import (
	"context"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/outputtext"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
)

// RecoveryInput is what a [RecoveryHandler] receives. History is an
// independent copy that the handler may keep and change. Cause is described
// with its field: a refusal or a rejection is a copy the handler may change,
// while turn exhaustion is the Run's own read-only error value. The value
// is passed to one handler call and not shared, so it needs no
// synchronization.
type RecoveryInput struct {
	// Execution describes the root execution; its Agent is the current
	// Agent, which the handler's output completes.
	Execution runinfo.ExecutionInfo
	// Cause is the recoverable error. Tell the causes apart with
	// [errors.Is] and [errors.As]; it is one of:
	//   - turn exhaustion, matching [ErrMaxTurnsExceeded] (and
	//     [ErrTotalTurnsExceeded] when the Run's total limit was hit): the
	//     Run's own error value, which the handler must not change;
	//   - a refusal, a [*RefusalError] whose Refusal field holds the
	//     model's text;
	//   - a rejected final answer, an [*output.Error] matching
	//     [output.ErrInvalidFinal].
	// A refusal or rejection is a copy that the handler may change without
	// effect on the Run.
	Cause error
	// History is an independent copy of the root execution's history,
	// including its user input. Every tool call in it has its result; a
	// refusal or a rejected answer is not part of it.
	History []items.Item
	// RejectedOutput is the rejected final text, from the model or from
	// the Agent's tool use behavior, when Cause is an [*output.Error];
	// empty otherwise.
	RejectedOutput string
	// Turns is the number of model invocations of the whole Run tree so
	// far, and RootTurns that of the root execution.
	Turns     int
	RootTurns int
}

// RecoveryDecision is what a [RecoveryHandler] decides. The zero value
// declines: the Run fails with the original error.
type RecoveryDecision struct {
	// Recover makes Output the final answer the Run completes with.
	Recover bool
	// Output is the final answer, used only when Recover is true.
	Output string
}

// RecoveryHandler decides what a Run whose root execution failed with a
// recoverable error returns (see [RecoveryInput.Cause] for the list; no
// other error reaches it). It is called on the Run's goroutine with the
// Run's context, one call at a time per Run, by concurrent Runs
// concurrently if the Runner is shared, so it must be safe for that; it
// should return promptly when ctx is done. See [WithRecoveryHandler].
type RecoveryHandler func(ctx context.Context, in RecoveryInput) (RecoveryDecision, error)

// ErrRecoveryHandler reports a [RecoveryHandler] that returned an error or
// panicked. The concrete error is a [*RecoveryHandlerError].
var ErrRecoveryHandler = errors.New("recovery handler failed")

// RecoveryHandlerError reports a failed [RecoveryHandler]. It matches
// [ErrRecoveryHandler], the error the handler returned, and the error the
// handler was recovering from, so code that checks for
// [ErrMaxTurnsExceeded] keeps working. It never includes a recovered
// panic's value.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. Cause
// is the original error value, shared and not copied. A nil pointer is not
// a valid error value.
type RecoveryHandlerError struct {
	// Err is the error the handler returned, or nil after a recovered
	// panic.
	Err error
	// Cause is the error the handler was called for.
	Cause error
}

// Error implements error.
func (e *RecoveryHandlerError) Error() string {
	msg := "agents: " + ErrRecoveryHandler.Error() + errfmt.CauseSuffix(e.Err, "function panicked")
	if e.Cause != nil {
		msg += " (recovering from: " + e.Cause.Error() + ")"
	}
	return msg
}

// Unwrap returns [ErrRecoveryHandler], the handler's error, and the
// original error.
func (e *RecoveryHandlerError) Unwrap() []error {
	errs := errfmt.WithCause(ErrRecoveryHandler, e.Err)
	if e.Cause != nil {
		errs = append(errs, e.Cause)
	}
	return errs
}

// WithRecoveryHandler makes fn decide what a Run returns when its root
// execution fails with a recoverable error:
//   - turn exhaustion: the root execution cannot start its next model turn
//     because its own turn limit ([WithMaxTurns]) or the Run's total limit
//     ([WithMaxTotalTurns]) is reached;
//   - a refusal ([*RefusalError]) of the current Agent; the refusal itself
//     is never recorded;
//   - a final answer, from the model or from the Agent's tool use behavior,
//     that does not satisfy the Agent's output type ([*output.Error]).
//     When [WithInvalidFinalOutputRetries] is configured, the Runner
//     exhausts those retries first, and fn sees the rejection that
//     exhausts them.
//
// No other error reaches fn: not errors of nested AgentTool executions
// (refusals there keep the [ToolErrorPolicy]), the tool-call and depth
// limits, guardrail tripwires, cancellation, or anything else.
//
// When fn recovers, its output becomes the current Agent's final answer,
// exactly like a model's: it is validated against the Agent's output type,
// checked by output guardrails, passed to the Agent end hooks, recorded as
// an assistant item (with its item event in a streaming Run), and committed
// to the Run's Session. The result's [agent.Result.Recovered] reports the
// cause without its content, no further turn is
// charged, and LastResponseID is empty.
// fn is called at most once per Run and makes no model call: an output it
// returns that fails to complete (rejected by the output type, say) fails
// the Run with that error. When fn declines, the Run fails with the
// original error. An fn that returns an error or panics fails the Run with
// a [*RecoveryHandlerError] that still matches the original error;
// cancellation of the Run takes precedence.
//
// A nil fn, or the option given twice, fails [New] with
// [ErrInvalidConfig].
func WithRecoveryHandler(fn RecoveryHandler) Option {
	return func(c *runnerConfig) error {
		if fn == nil {
			return fmt.Errorf("agents: %w: recovery handler is nil", ErrInvalidConfig)
		}
		if c.recoveryHandler != nil {
			return fmt.Errorf("agents: %w: recovery handler given more than once", ErrInvalidConfig)
		}
		c.recoveryHandler = fn
		return nil
	}
}

// recoverable reports whether stepErr, the error of a root execution step
// whose result is res, is one a [RecoveryHandler] may recover from: the
// very error the SDK marked in res where it raised it, never one that only
// has its type or wraps it. in is completed with the handler's Cause and
// RejectedOutput.
func recoverable(res stepResult, stepErr error, in *RecoveryInput) bool {
	if res.recoverable == nil || stepErr != res.recoverable {
		return false
	}
	switch e := stepErr.(type) {
	case *RefusalError:
		own := *e // the handler gets a copy it may change
		in.Cause = &own
	case *output.Error:
		own := *e
		in.Cause, in.RejectedOutput = &own, outputtext.Text(e)
	default: // a turn admission error
		if !errors.Is(e, ErrMaxTurnsExceeded) {
			return false
		}
		in.Cause = e
	}
	return true
}

// handleStepError runs the Runner's recovery handler for an error of the
// root execution's step, if it is recoverable. ok is false when the handler
// does not apply or declines; the caller then returns stepErr unchanged.
func (r *executor) handleStepError(ctx context.Context, state *runState, step stepResult, stepErr error) (res *agent.Result, ok bool, err error) {
	if r.recoveryHandler == nil || state.depth != 0 {
		return nil, false, nil
	}
	in := RecoveryInput{Execution: state.execInfo(state.current), Turns: state.budget.turns, RootTurns: state.turn}
	if !recoverable(step, stepErr, &in) {
		return nil, false, nil
	}
	original := stepErr
	in.History = items.Clone(state.items)
	d, herr := callRecovered(func() (RecoveryDecision, error) { return r.recoveryHandler(ctx, in) })
	if cerr := cancelled(ctx, "during recovery handler"); cerr != nil {
		return nil, true, cerr
	}
	if herr != nil {
		return nil, true, &RecoveryHandlerError{Err: panicCause(herr), Cause: original}
	}
	if !d.Recover {
		return nil, false, nil
	}
	done, err := state.complete(ctx, d.Output, []items.Item{{Kind: items.ItemAssistant, Text: d.Output}})
	if err != nil {
		return nil, true, err // a completion error reaches no handler
	}
	if res, err = r.completedResult(state, done); err != nil {
		return nil, true, err
	}
	res.Recovered = recoveredCause(original)
	return res, true, nil
}

// recoveredCause is what a successful result keeps of the error a
// RecoveryHandler recovered from. It matches the same sentinels and
// concrete types with [errors.Is] and [errors.As], but holds no model
// content, so that logging or serializing a successful result exposes
// nothing the Run's errors do not: a [*RefusalError] has an empty Refusal,
// and an [*output.Error] keeps its AgentID, Reason and sanitized Err but not
// the rejected text. Turn exhaustion carries no model content and is kept
// as is.
func recoveredCause(err error) error {
	switch e := err.(type) {
	case *RefusalError:
		return &RefusalError{}
	case *output.Error:
		return &output.Error{AgentID: e.AgentID, Reason: e.Reason, Err: e.Err}
	default:
		return err
	}
}
