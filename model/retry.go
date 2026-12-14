package model

import (
	"context"
	"fmt"
	"time"

	"github.com/gogol-ai/agents-go/runinfo"
)

// Retry is a policy for retrying failed model calls, set in
// [Settings.Retry]; without one the Runner applies [DefaultRetry]. The
// Runner retries a call that failed with an
// error the policy accepts, waiting between attempts with exponential
// backoff and jitter. All attempts belong to one turn: retries charge no
// turn, the LLM start hook fires once, and only the successful response's
// usage counts.
//
// A wait is longer when the error asks for it with a method
// RetryAfter() (time.Duration, bool), up to 60 seconds. A done context, an
// invalid response or stream, and a streaming call that already delivered
// an event are never retried, whatever ShouldRetry says. Waiting runs on the
// Run's goroutine and ends at once on cancellation.
//
// Retry is plain data: a pointer to it in [Settings.Retry] is copied by
// [CloneSettings] (the struct is copied, ShouldRetry is shared). The zero
// value is valid and disables retrying. ShouldRetry is a callback and must be
// safe for concurrent use when the Settings are used by concurrent Runs
// (conditionally safe: on ShouldRetry); the Runner calls it on the Run's
// goroutine with the Run's context.
type Retry struct {
	// MaxRetries is the number of retries after the first attempt. Zero
	// disables retrying.
	MaxRetries int
	// InitialBackoff is the wait before the first retry. It must be
	// positive when MaxRetries is.
	InitialBackoff time.Duration
	// MaxBackoff caps the wait. It must be at least InitialBackoff.
	MaxBackoff time.Duration
	// ShouldRetry decides whether a failed call is retried. It is called on
	// the Run's goroutine; a panic counts as "do not retry". When nil, an
	// error is retried if it or an error it wraps has a method
	// Retryable() bool that returns true.
	ShouldRetry func(ctx context.Context, in RetryInput) bool
}

// DefaultRetry returns the policy the Runner applies when the effective
// settings of a request carry none: 2 retries, waiting 0.5 s before the
// first and at most 8 s, and the default decision (errors that report
// themselves retryable). Each call returns a new value the caller owns. Set
// [Settings.Retry] to another policy to replace it, or to a zero Retry to
// disable retrying.
func DefaultRetry() *Retry {
	return &Retry{MaxRetries: 2, InitialBackoff: 500 * time.Millisecond, MaxBackoff: 8 * time.Second}
}

// RetryInput is what a [Retry.ShouldRetry] function receives. It is passed by
// value; Err is the provider's error and is shared, not copied. Concurrency:
// not concurrent-safe (plain data).
type RetryInput struct {
	// ExecutionInfo describes the execution making the call.
	runinfo.ExecutionInfo
	// Err is the error of the failed attempt.
	Err error
	// Attempt is the number of retries already made for this call.
	Attempt int
}

// Validate reports an invalid policy with an error matching
// [ErrInvalidSettings]. The zero Retry is valid. Validate on a nil *Retry
// panics; [ValidateSettings] skips a nil Retry. It only reads p.
func (p *Retry) Validate() error {
	switch {
	case p.MaxRetries < 0:
		return fmt.Errorf("%w: retry: max retries must not be negative", ErrInvalidSettings)
	case p.InitialBackoff < 0 || p.MaxBackoff < 0:
		return fmt.Errorf("%w: retry: backoff must not be negative", ErrInvalidSettings)
	case p.MaxRetries > 0 && p.InitialBackoff == 0:
		return fmt.Errorf("%w: retry: initial backoff must be positive when retrying", ErrInvalidSettings)
	case p.MaxRetries > 0 && p.MaxBackoff < p.InitialBackoff:
		return fmt.Errorf("%w: retry: max backoff must be at least the initial backoff", ErrInvalidSettings)
	}
	return nil
}
