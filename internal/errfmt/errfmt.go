// Package errfmt holds the small helpers shared by the SDK packages to build
// error values and messages.
package errfmt

import "fmt"

// WithCause returns sentinel and cause, when there is one, for the Unwrap
// method of an error type.
func WithCause(sentinel, cause error) []error {
	if cause == nil {
		return []error{sentinel}
	}
	return []error{sentinel, cause}
}

// CauseSuffix returns the end of an error type's message: ": " and the
// cause, or ": " and onNil for a nil cause (nothing when onNil is empty).
func CauseSuffix(cause error, onNil string) string {
	switch {
	case cause != nil:
		return ": " + cause.Error()
	case onNil != "":
		return ": " + onNil
	}
	return ""
}

// ApplyOptions applies opts to cfg in order and stops at the first failure.
// A nil option fails with sentinel; prefix names the value being built.
func ApplyOptions[C any, O ~func(*C) error](cfg *C, opts []O, sentinel error, prefix string) error {
	for i, opt := range opts {
		if opt == nil {
			return fmt.Errorf("agents: %w: %soption %d is nil", sentinel, prefix, i)
		}
		if err := opt(cfg); err != nil {
			return err
		}
	}
	return nil
}

// MaxKindInError bounds how much of a provider-supplied string is echoed
// into an error message.
const MaxKindInError = 32

// MaxNameLen bounds the length of a name checked by [ValidateName] for a
// tool, a guardrail, or an output schema, in bytes. tool.MaxNameLen is this
// value.
const MaxNameLen = 64

func Truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// InvalidOption wraps the failure of an option with sentinel; a nil err
// stays nil.
func InvalidOption(sentinel, err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("agents: %w: %s", sentinel, err)
}

// ValidateName checks a model-visible name: 1-max letters, digits, '_' or
// '-'. Errors match sentinel; label names the value in them.
func ValidateName(sentinel error, label, name string, max int) error {
	if name == "" || len(name) > max {
		return fmt.Errorf("agents: %w: %s must be 1-%d characters", sentinel, label, max)
	}
	for _, c := range name {
		isLetter := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
		if !isLetter && (c < '0' || c > '9') && c != '_' && c != '-' {
			return fmt.Errorf("agents: %w: %s %q may contain only letters, digits, '_' and '-'",
				sentinel, label, Truncate(name, MaxKindInError))
		}
	}
	return nil
}

// OutputSizeError reports an output of n bytes over limit with sentinel; kind
// is "tool" or "agent tool". It returns nil when n is within the limit.
func OutputSizeError(sentinel error, limit int, kind, name string, n int) error {
	if n <= limit {
		return nil
	}
	return fmt.Errorf("%w: %s %q output is %d bytes, limit %d", sentinel, kind, name, n, limit)
}
