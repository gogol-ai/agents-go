package tool

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/gogol-ai/agents-go/internal/errfmt"
)

// TimeoutOutput is the model-visible Output of a timed-out call that the
// Runner's runner.ToolErrorPolicy (LimitExceeded) returns to the model. It
// contains no handler details.
const TimeoutOutput = `{"error":"tool timed out"}`

// ErrTimeout reports a function tool call that exceeded its timeout, when
// the Runner's runner.ToolErrorPolicy aborts on limits (LimitExceeded). It
// also matches [ErrExecution]. The concrete error is a [*TimeoutError],
// reachable with [errors.As]. Match with [errors.Is], also through wrapping.
var ErrTimeout = fmt.Errorf("tool timed out: %w", ErrExecution)

// TimeoutError reports a function tool call that exceeded its timeout.
// It matches [ErrTimeout] and [ErrExecution] with [errors.Is] (Unwrap returns
// ErrTimeout), and is extracted with [errors.As]. Concurrency: not
// concurrent-safe (plain data; built by the Runner per failure). The zero value
// is a valid error.
type TimeoutError struct {
	// Tool is the tool's name.
	Tool string
	// CallID is the model-assigned call ID.
	CallID string
	// Timeout is the tool's timeout.
	Timeout time.Duration
}

// Error implements error.
func (e *TimeoutError) Error() string {
	return fmt.Sprintf("agents: %s: tool %q (call %q) exceeded %s",
		ErrTimeout, errfmt.Truncate(e.Tool, errfmt.MaxKindInError), errfmt.Truncate(e.CallID, errfmt.MaxKindInError), e.Timeout)
}

// Unwrap returns ErrTimeout.
func (e *TimeoutError) Unwrap() error { return ErrTimeout }

// WithTimeout limits each call of a function tool to d. The handler's
// context gets a deadline d after the call starts. A call whose deadline has
// passed when the handler returns is a timeout, whatever the handler
// returned; the Runner's runner.ToolErrorPolicy (LimitExceeded) decides what
// follows.
//
// Timeouts are cooperative: the SDK cannot stop a handler, so one that
// ignores its context delays the Run until it returns. d must be positive
// (otherwise construction fails with [ErrInvalidTool]); given more than once,
// the last value wins.
func WithTimeout(d time.Duration) Option {
	return func(c *config) error {
		if d <= 0 {
			return fmt.Errorf("agents: %w: timeout must be positive, got %s", ErrInvalidTool, d)
		}
		c.timeout = d
		return nil
	}
}

// WithDeadline returns invoke with its context limited to d. A call is a
// timeout when the deadline has passed by the time the handler returns and
// ctx itself is not done, so a cancelled Run stays a cancellation; the
// outcome is then Outcome{TimedOut: true} and invoke's own result is
// discarded. A d that is not positive times out at once. invoke must not be
// nil. The result is single-use as invoke is (see [Invocation]).
func WithDeadline(invoke Invocation, d time.Duration) Invocation {
	return func(ctx context.Context) (Outcome, error) {
		tctx, cancel := context.WithTimeout(ctx, d)
		defer cancel()
		out, err := invoke(tctx)
		if ctx.Err() == nil && errors.Is(tctx.Err(), context.DeadlineExceeded) {
			return Outcome{TimedOut: true}, nil
		}
		return out, err
	}
}
