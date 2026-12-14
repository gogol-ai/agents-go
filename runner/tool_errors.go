package runner

import (
	"errors"
)

// ErrToolNotFound reports a model call to a tool the Agent does not have. A
// Run fails with an error that matches it with errors.Is; see
// [ToolErrorPolicy] (NotFound). It is a sentinel value: do not reassign it.
var ErrToolNotFound = errors.New("tool not found")

// ErrDuplicateToolCall reports a tool call ID that was already used in
// the same Run, either repeated or with a conflicting tool or arguments. A
// Run fails with an error that matches it with errors.Is. It is a sentinel
// value: do not reassign it.
var ErrDuplicateToolCall = errors.New("duplicate tool call")
