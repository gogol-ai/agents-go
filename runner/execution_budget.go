package runner

import (
	"context"
	"fmt"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/callctx"
	"github.com/gogol-ai/agents-go/model"
)

// executionBudget is owned by one root Run and shared by pointer with every
// nested AgentTool execution of that Run. The whole Run tree executes on the
// Run's goroutine, so it needs no synchronization. It never leaves the Run.
type executionBudget struct {
	// receivedResponse reports that a model response has arrived, in this
	// execution or in the paused Run it resumes. It is what tells a Run that
	// spent nothing from one whose provider reported no usage.
	receivedResponse bool
	maxTotalTurns    int
	turns            int // model turns consumed by every execution of the Run
	maxToolCalls     int
	toolCalls        int // tool invocations accepted across every execution
	maxDepth         int
	// maxModelAttempts is the limit on provider calls, retries included;
	// zero means none. attempts counts them across every execution.
	maxModelAttempts int
	attempts         int
	usage            model.Usage // token usage of every model response of the Run
	// maxTotalTokens is the limit on usage.TotalTokens; zero means none.
	maxTotalTokens int64
	// unaccounted reports that a model response of the Run, in any
	// execution or before a pause, reported no usage or usage that failed
	// validation. It is recorded with or without a limit, so a Run resumed
	// under one still knows; only a limit makes it refuse provider calls.
	unaccounted bool

	// elapsed is the execution time spent before the current stretch of the
	// Run (restored from a resumed state). dur is the stretch being
	// executed, nil outside a root Run's execution.
	elapsed time.Duration
	dur     *runDuration
}

// elapsedNow returns the execution time spent so far, the running stretch
// included.
func (b *executionBudget) elapsedNow() time.Duration {
	if b.dur == nil {
		return b.elapsed
	}
	return b.dur.elapsed()
}

// runClock is the time source of the measured execution time. Tests replace
// it; the context deadline of the limit always uses the real clock.
var runClock = time.Now

// errDurationCause is the cause of the context the duration limit cancels,
// and the base of every error the limit produces, so that all of them match
// both [ErrDurationExceeded] and [context.DeadlineExceeded].
var errDurationCause = fmt.Errorf("%w: %w", ErrDurationExceeded, context.DeadlineExceeded)

// runDuration is one stretch of execution of a root Run: from its start or
// its resume to its end or its next pause, from the first thing it does
// (a Session load included) to the last (a Session commit included). The time
// is measured whether or not a limit is set, so a Run resumed under another
// Runner continues with what it has really spent.
type runDuration struct {
	limit   time.Duration // zero: none
	prior   time.Duration // spent before this stretch
	started time.Time
	ctx     context.Context
	cancel  context.CancelFunc
}

// beginDuration starts a stretch of a root Run that has already spent prior,
// and returns the context the stretch runs under: parent, or a child that is
// cancelled with [errDurationCause] when the limit is reached. The caller
// ends the stretch with end.
func (r *executor) beginDuration(parent context.Context, prior time.Duration) (context.Context, *runDuration) {
	// Every stretch of a root Run starts here: a Run started from a tool
	// handler's context must not report the outer call as its own.
	parent = callctx.Hide(parent)
	d := &runDuration{limit: r.config.MaxDuration, prior: prior, started: runClock(), ctx: parent, cancel: func() {}}
	if d.limit > 0 {
		// A budget that is already spent gives a context that is already
		// cancelled, with the same cause.
		d.ctx, d.cancel = context.WithTimeoutCause(parent, d.limit-prior, errDurationCause)
	}
	return d.ctx, d
}

// attach lets the pauses of state's Run record the time spent.
func (d *runDuration) attach(state *runState) {
	if state.budget != nil {
		state.budget.dur = d
	}
}

func (d *runDuration) elapsed() time.Duration { return d.prior + runClock().Sub(d.started) }

// end releases the stretch's timer.
func (d *runDuration) end() { d.cancel() }

// settle gives the outcome of the stretch its final classification. When the
// limit was the first thing to cancel the stretch's context, the Run did not
// finish in time: an error that follows, whatever it is, and a success too
// (a stream consumer may have kept the Run past the limit after its last
// model response) become an error matching [ErrDurationExceeded]. The
// caller's own deadline never does: [context.Cause] keeps the first cause,
// so a parent that expired first, or at the same time, is not this limit.
// The Run's pause and a failed Session commit are outcomes of their own and
// stay as they are.
func (d *runDuration) settle(res *agent.Result, err error) (*agent.Result, error) {
	if d.limit <= 0 || context.Cause(d.ctx) != errDurationCause {
		return res, err
	}
	switch err.(type) {
	case *InterruptedError, *SessionCommitError:
		return res, err
	}
	if err == nil {
		// The model answered and its tokens were spent.
		return nil, &runUsageError{err: durationExceeded(d.limit, nil), usage: res.Usage, known: true}
	}
	return res, durationExceeded(d.limit, err)
}

// durationExceeded builds every error of the duration limit.
func durationExceeded(limit time.Duration, cause error) error {
	if cause == nil {
		return fmt.Errorf("agents: %w: limit is %s", errDurationCause, limit)
	}
	return fmt.Errorf("agents: %w: limit is %s: %w", errDurationCause, limit, cause)
}

// contextError is ctx.Err(), carrying the cause of the duration limit when it
// is what cancelled ctx.
func contextError(ctx context.Context) error {
	err := ctx.Err()
	if err != nil && context.Cause(ctx) == errDurationCause {
		return errDurationCause
	}
	return err
}

// newExecutionBudget returns a fresh budget for one root Run.
func newExecutionBudget(c RunConfig) *executionBudget {
	maxTotal := c.MaxTotalTurns
	if maxTotal == 0 {
		maxTotal = c.MaxTurns
	}
	return &executionBudget{maxTotalTurns: maxTotal, maxToolCalls: c.MaxToolCalls, maxDepth: c.MaxAgentToolDepth,
		maxModelAttempts: c.MaxModelAttempts, maxTotalTokens: c.MaxTotalTokens}
}

// admitModelTurn checks the shared turn limit, then the execution-local
// turn limit, then whether any provider call is left, and returns the first
// that is exhausted, so a turn limit is reported ahead of
// [ErrModelAttemptsExceeded]. The attempt itself is charged later, by
// admitModelAttempt, on each provider call; checking here keeps an
// exhausted Run from counting a turn or firing model hooks for a call that
// cannot be made. It charges both turn counters immediately before the
// provider call.
func (b *executionBudget) admitModelTurn(s *runState) error {
	if err := b.checkModelTurn(s); err != nil {
		return err
	}
	b.turns++
	s.turn++
	return nil
}

// checkModelTurn reports the error admitModelTurn would fail with, and
// charges nothing. The turn limits come first, then the attempt limit, then
// the token limit, so the older limits keep their errors when several are
// exhausted at once.
func (b *executionBudget) checkModelTurn(s *runState) error {
	if b.turns >= b.maxTotalTurns {
		return fmt.Errorf("agents: %w: limit is %d", ErrTotalTurnsExceeded, b.maxTotalTurns)
	}
	if s.turn >= s.maxTurns {
		if s.depth > 0 {
			return &turnLimitError{state: s, limit: s.maxTurns}
		}
		return fmt.Errorf("agents: %w: limit is %d", ErrMaxTurnsExceeded, s.maxTurns)
	}
	if err := b.checkAttempts(); err != nil {
		return err
	}
	return b.checkTokens()
}

// attemptsExhausted reports that no provider call is left.
func (b *executionBudget) attemptsExhausted() bool {
	return b.maxModelAttempts > 0 && b.attempts >= b.maxModelAttempts
}

func (b *executionBudget) checkAttempts() error {
	if b.attemptsExhausted() {
		return fmt.Errorf("agents: %w: limit is %d", ErrModelAttemptsExceeded, b.maxModelAttempts)
	}
	return nil
}

// checkTokens refuses a provider call once the Run's accounted usage has
// reached the token limit, or when a response's usage could not be
// accounted, which leaves the limit unenforceable. Without a limit it
// refuses nothing. A saturated total has reached any limit.
func (b *executionBudget) checkTokens() error {
	if b.maxTotalTokens <= 0 {
		return nil
	}
	if b.unaccounted {
		return fmt.Errorf("agents: %w: limit is %d, and the usage of a model response was not reported or was invalid",
			ErrTokenBudgetExceeded, b.maxTotalTokens)
	}
	if b.usage.TotalTokens >= b.maxTotalTokens {
		return fmt.Errorf("agents: %w: %d tokens used, limit is %d", ErrTokenBudgetExceeded, b.usage.TotalTokens, b.maxTotalTokens)
	}
	return nil
}

// admitModelAttempt charges one provider call, or fails without charging.
// Usage changes only when a call succeeds, after the retry loop, so within
// one turn's retries the token check can only repeat the turn's admission;
// it stays as a safeguard.
func (b *executionBudget) admitModelAttempt() error {
	if err := b.checkAttempts(); err != nil {
		return err
	}
	if err := b.checkTokens(); err != nil {
		return err
	}
	b.attempts++
	return nil
}

// reserveToolCalls consumes n tool invocations, or fails without consuming
// anything if that would exceed the limit.
func (b *executionBudget) reserveToolCalls(n int) error {
	if n > b.maxToolCalls-b.toolCalls {
		return fmt.Errorf("agents: %w: %d call(s) requested, %d of %d remaining",
			ErrToolCallBudgetExceeded, n, b.maxToolCalls-b.toolCalls, b.maxToolCalls)
	}
	b.toolCalls += n
	return nil
}

// addUsage counts one model response's usage; nil means none was reported.
// A negative count is an invalid model response and counts nothing. Both
// record the response as unaccounted; usage with every count zero is
// accounted.
func (b *executionBudget) addUsage(u *model.Usage) error {
	b.receivedResponse = true
	if u == nil {
		b.unaccounted = true
		return nil
	}
	if err := u.Validate(); err != nil {
		b.unaccounted = true
		return err
	}
	b.usage.Add(*u)
	return nil
}
