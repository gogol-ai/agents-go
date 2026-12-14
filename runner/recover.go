package runner

import "errors"

// errPanicked marks a recovered panic of an application function. Its value
// is never exposed: error types record a nil cause instead (see panicCause).
var errPanicked = errors.New("function panicked")

// callRecovered runs fn, turning a panic into errPanicked without its value.
func callRecovered[T any](fn func() (T, error)) (v T, err error) {
	defer func() {
		if r := recover(); r != nil {
			var zero T
			v, err = zero, errPanicked
		}
	}()
	return fn()
}

// callRecoveredErr is callRecovered for a function without a result value.
func callRecoveredErr(fn func() error) error {
	_, err := callRecovered(func() (struct{}, error) { return struct{}{}, fn() })
	return err
}

// panicCause returns err as the cause an error type records: nil for a
// recovered panic, whose error message then says that the function panicked.
func panicCause(err error) error {
	if err == errPanicked {
		return nil
	}
	return err
}
