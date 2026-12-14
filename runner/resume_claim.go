package runner

import (
	"context"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/runinfo"
)

// ResumeClaimFunc claims a stored paused state before a resume runs any of
// its paused batch. It returns nil when the claim is confirmed, and an error
// when the state must not be resumed here, for example because another
// worker claimed it first. See [WithResumeClaim].
type ResumeClaimFunc func(ctx context.Context, claim ResumeClaim) error

// ResumeClaim describes the resume being claimed.
type ResumeClaim struct {
	// RunID is the ID of the paused Run ([RunState.RunID]).
	RunID runinfo.RunID
	// PauseID is the ID of the paused state ([RunState.PauseID]), the same
	// for every copy of it: the key to claim by.
	PauseID string
	// Agent is the name of the Agent the Run resumes with.
	Agent string
	// Calls is every call of the paused batch, in call order. The slice is
	// a fresh copy that the claim function owns.
	Calls []ClaimedCall
}

// ClaimedCall is one call of a claimed batch.
type ClaimedCall struct {
	// CallID is the call's ID, as the model returned it.
	CallID string
	// Tool is the name of the tool the call requests.
	Tool string
	// Status is the answer the call gets from the batch as prepared at
	// resume, before tool guardrails run.
	Status CallStatus
}

// CallStatus is the answer a call of a claimed batch gets. It is decided
// from the batch as prepared at resume, so it may differ from the batch as
// paused when the Agent changed in between, in this order of precedence:
// [CallRejected], [CallInvalidArguments], [CallUnresolved], [CallApproved],
// [CallNotRequired]. It describes the call before tool guardrails run and
// does not promise that a handler runs: a guardrail can still reject an
// approved call.
type CallStatus string

const (
	// CallRejected marks a call the application rejected: it gets the
	// rejection result, whatever its arguments.
	CallRejected CallStatus = "rejected"
	// CallInvalidArguments marks a call answered for its arguments, before
	// the pause or now (under Arguments: [ReturnErrorToModel]).
	CallInvalidArguments CallStatus = "invalid_arguments"
	// CallUnresolved marks a call kept as unresolved (under
	// NotFound: [ReturnErrorToModel]).
	CallUnresolved CallStatus = "unresolved"
	// CallApproved marks a call that needed approval and was approved.
	CallApproved CallStatus = "approved"
	// CallNotRequired marks a call that needed no approval.
	CallNotRequired CallStatus = "not_required"
)

// WithResumeClaim makes every resume ([Runner.Resume] and
// [Runner.ResumeStreamed], with or without [WithSession]) call fn exactly once, so that an
// application storing paused states resumes each of them at most once even
// when several workers hold copies of it.
//
// The call comes after every check that can refuse the resume without
// consuming the state: the state's validation, the Agent graph, the Session
// check of a Session-backed state, a batch that no longer fits the Agent,
// and a check of ctx made right before the call. It comes before the first
// rejection result, tool guardrail, tool hook, or handler of the paused
// batch. A resume the SDK refuses therefore never leaves a claimed state
// behind. A streaming resume claims when its events are ranged over, after
// its [AgentUpdatedEvent]; a stream that is never ranged over, or whose
// consumer stops at that event, does not claim and runs nothing.
//
// When fn returns nil the claim is confirmed and the state is used,
// whatever happens next: a failure, a cancellation (ctx is checked again
// right after the claim), a new pause (which has a new pause ID), or a
// completion. Do not resume it again. When fn returns an error or panics,
// the resume fails with an error matching [ErrResumeClaimRejected] that
// wraps the error (a panic's value is not reported) and carries the paused
// Run's usage ([UsageFromError]); nothing of the batch runs, and the state
// value is not consumed. A done ctx or the duration limit does not hide the
// claim error: the error then matches both.
//
// The claim must be atomic in the application's store, for example a
// conditional insert keyed by [ResumeClaim.PauseID]:
//
//	INSERT INTO resume_claims (pause_id, run_id) VALUES ($1, $2)
//	ON CONFLICT (pause_id) DO NOTHING
//
// with an error when no row was inserted. An error does not mean that no
// claim exists: a store may have committed before a connection was lost.
// Recovering from such an uncertain outcome is the application's job. The
// protection holds only if every Runner that may resume the stored states
// claims against the same store; a worker without the claim function resumes
// without the check.
//
// fn runs on the goroutine executing the Run and may be called concurrently
// by different Runs of the Runner; it should honor ctx's cancellation and
// deadline. A worker that crashes after its claim leaves the state claimed:
// whether another worker may take it over (leases, expiry) is the
// application's policy, and the SDK does not make the takeover's side
// effects exactly-once (see [tool.CallInfo.Key]).
//
// A nil fn, or the option given twice, fails [New] with [ErrInvalidConfig].
func WithResumeClaim(fn ResumeClaimFunc) Option {
	return func(c *runnerConfig) error {
		if fn == nil {
			return fmt.Errorf("agents: %w: resume claim function is nil", ErrInvalidConfig)
		}
		if c.resumeClaim != nil {
			return fmt.Errorf("agents: %w: resume claim function given more than once", ErrInvalidConfig)
		}
		c.resumeClaim = fn
		return nil
	}
}

// claimResume runs at the claim point of a resumed batch, prepared from
// replay: a check of ctx, the claim, and a check of ctx after it. A failure
// before or of the claim releases the state; a failure after it does not.
func (r *executor) claimResume(ctx context.Context, state *runState, replay *pendingBatch, prepared []preparedCall) error {
	var claim ResumeClaim
	if r.resumeClaim != nil {
		// The claim is built before the check, so that no work is left
		// between the check and the call.
		claim = ResumeClaim{RunID: state.runID, Agent: state.current.Name(), Calls: replay.claimedCalls(prepared)}
		if replay.source != nil {
			claim.PauseID = replay.source.cp.PauseID
		}
	}
	if err := cancelled(ctx, "before the resumed batch"); err != nil {
		replay.release()
		return err
	}
	if r.resumeClaim == nil {
		return nil
	}
	if err := callRecoveredErr(func() error { return r.resumeClaim(ctx, claim) }); err != nil {
		replay.release()
		return claimRejected(err)
	}
	return cancelled(ctx, "after the resume claim")
}

// resumeClaimError is the error of this execution's own failed claim, so
// that runLoop can tell it from an error that only wraps
// [ErrResumeClaimRejected], such as one a tool handler returned.
type resumeClaimError struct{ err error }

func (e *resumeClaimError) Error() string { return e.err.Error() }
func (e *resumeClaimError) Unwrap() error { return e.err }

// withContext returns the error joined with ctx's error when ctx is done
// and the error does not match it yet, so that neither hides the other. It
// reads ctx when the Run is about to return, not when the claim failed.
func (e *resumeClaimError) withContext(ctx context.Context) error {
	if cerr := ctx.Err(); cerr != nil && !errors.Is(e.err, cerr) {
		return fmt.Errorf("%w: run cancelled: %w", e.err, cerr)
	}
	return e.err
}

// claimRejected builds the error of a failed claim.
func claimRejected(err error) error {
	if err == errPanicked {
		return &resumeClaimError{fmt.Errorf("agents: %w: function panicked", ErrResumeClaimRejected)}
	}
	return &resumeClaimError{fmt.Errorf("agents: %w: %w", ErrResumeClaimRejected, err)}
}

// claimedCalls describes every prepared call of the replayed batch with its
// status, in the precedence [CallStatus] documents. prepared holds the
// batch's calls in order, as prepareBatch returns them.
func (p *pendingBatch) claimedCalls(prepared []preparedCall) []ClaimedCall {
	out := make([]ClaimedCall, len(prepared))
	for i, c := range prepared {
		pc := p.calls[i]
		needs := pc.status == callNeedsApproval
		status := CallNotRequired
		switch {
		case needs && pc.decision != nil && !pc.decision.approved:
			status = CallRejected
		case c.rejection != "":
			status = CallInvalidArguments
		case c.unresolved:
			status = CallUnresolved
		case needs:
			status = CallApproved
		}
		out[i] = ClaimedCall{CallID: c.call.ID, Tool: c.call.Name, Status: status}
	}
	return out
}
