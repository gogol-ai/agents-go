package model

import (
	"errors"
	"fmt"
)

// Model boundary errors. They are declared once here and moved with the
// provider boundary types. All are sentinels without fields: match them with
// [errors.Is], also through wrapping; they are immutable.
var (
	// ErrInvalidResponse reports a structurally malformed Response.
	ErrInvalidResponse = errors.New("invalid model response")

	// ErrUnsupportedAction reports a well-formed model output whose kind
	// is not handled by the currently implemented execution capabilities.
	// Such outputs are rejected; they are never executed or ignored.
	ErrUnsupportedAction = errors.New("unsupported model action")

	// ErrNoRoute reports that a routing provider ([Router], such
	// as [MultiProvider]) has no provider for a model name. A Run fails
	// with it before any model call when an Agent reachable from its
	// starting Agent has such a model. The Agent itself is valid and may
	// run with another provider.
	ErrNoRoute = errors.New("no model route")
)

// ErrInvalidStream reports a malformed streamed model response: an
// event of unknown kind, a delta after or a second completed event, a
// completed event without a response, or a stream that ends without one. It
// wraps [ErrInvalidResponse], so errors.Is(err, ErrInvalidResponse) is true
// for it too.
var ErrInvalidStream = fmt.Errorf("invalid model stream: %w", ErrInvalidResponse)

// ErrInvalidSettings reports invalid [Settings] given to
// WithModelSettings or WithDefaultModelSettings. Errors from agent.New
// also match agent.ErrInvalid, and errors from runner.New also match
// runner.ErrInvalidConfig. [ValidateSettings] and [Retry.Validate] return
// errors that match it.
var ErrInvalidSettings = errors.New("invalid model settings")

// ErrInvalidRoute reports an invalid [MultiProvider] configuration: an empty
// or duplicate route prefix, a nil provider, or no route at all. The errors of
// [NewMultiProvider] match it.
var ErrInvalidRoute = errors.New("invalid route configuration")
