package runner

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

// maxRequestedRetryWait caps a wait an error requests through RetryAfter.
const maxRequestedRetryWait = 60 * time.Second

// retrySleep waits d or until ctx is done. Tests replace it.
var retrySleep = func(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// retryJitter returns a value in [0, n). Tests replace it.
var retryJitter = func(n int64) int64 { return rand.Int64N(n) }

// defaultRetry is the policy of a request whose settings carry none.
var defaultRetry = model.DefaultRetry()

// invokeWithRetry calls the provider under the request's retry policy, or
// [model.DefaultRetry] when it has none, on the Run's goroutine. Every
// attempt sends the same request.
func (r *executor) invokeWithRetry(ctx context.Context, state *runState, req model.Request) (model.Response, error) {
	policy := cmp.Or(req.Settings.Retry, defaultRetry)
	for attempt := 0; ; attempt++ {
		if err := state.budget.admitModelAttempt(); err != nil {
			return model.Response{}, err
		}
		delivered := false
		resp, err := r.invokeModel(ctx, state, req, &delivered)
		if err == nil || attempt >= policy.MaxRetries || delivered || !retryable(ctx, state, policy, err, attempt) {
			return resp, err
		}
		if state.budget.attemptsExhausted() {
			// Retrying would fail at once: do not wait for it.
			return resp, fmt.Errorf("agents: %w: limit is %d: %w",
				ErrModelAttemptsExceeded, state.budget.maxModelAttempts, err)
		}
		if werr := retrySleep(ctx, retryWait(policy, attempt, err)); werr != nil {
			return model.Response{}, fmt.Errorf("agents: run cancelled while waiting to retry the model call: %w", werr)
		}
	}
}

// retryable reports whether a failed attempt may be retried.
func retryable(ctx context.Context, state *runState, policy *model.Retry, err error, attempt int) bool {
	if ctx.Err() != nil || err == errStreamClosed ||
		errors.Is(err, model.ErrInvalidStream) || errors.Is(err, model.ErrInvalidResponse) {
		return false
	}
	if policy.ShouldRetry == nil {
		var r interface{ Retryable() bool }
		return errors.As(err, &r) && r.Retryable()
	}
	in := model.RetryInput{ExecutionInfo: state.execInfo(state.current), Err: err, Attempt: attempt}
	ok, perr := callRecovered(func() (bool, error) { return policy.ShouldRetry(ctx, in), nil })
	return perr == nil && ok
}

// retryWait returns the wait before retry n (from 0): exponential from the
// initial backoff, capped, with equal jitter, and at least what the error
// requests through RetryAfter, up to maxRequestedRetryWait.
func retryWait(policy *model.Retry, n int, err error) time.Duration {
	d := policy.InitialBackoff
	for i := 0; i < n && d < policy.MaxBackoff; i++ {
		if d > policy.MaxBackoff/2 {
			d = policy.MaxBackoff
			break
		}
		d *= 2
	}
	d = min(d, policy.MaxBackoff)
	if half := int64(d / 2); half > 0 {
		d = time.Duration(half + retryJitter(half+1))
	}
	var ra interface {
		RetryAfter() (time.Duration, bool)
	}
	if errors.As(err, &ra) {
		if want, ok := ra.RetryAfter(); ok && want > d {
			d = min(want, maxRequestedRetryWait)
		}
	}
	return d
}
