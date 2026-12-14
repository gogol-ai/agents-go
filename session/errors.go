package session

import "errors"

var (
	// ErrConflict reports a conditional append whose expected version
	// is no longer current, because another writer appended, cleared, or
	// removed items since the history was loaded. Session implementations
	// return errors matching it; nothing of the rejected batch is stored.
	// Match it with [errors.Is], also through wrapping; it is a sentinel
	// with no fields and is immutable.
	ErrConflict = errors.New("session version conflict")

	// ErrInvalidHistory reports loaded history that is structurally
	// invalid or inconsistent: an item with missing or unrelated fields, a
	// tool result that answers no earlier pending call, a call without
	// exactly one result, or a repeated call ID. [Memory] also returns
	// it for invalid items passed to Append, and [EncodeItem] and
	// [DecodeItem] for items and data that are not valid. Match it with
	// [errors.Is], also through wrapping; it is a sentinel with no fields
	// and is immutable. Memory checks the shape of a batch before its
	// version, so a batch that is both invalid and stale reports this error,
	// not [ErrConflict].
	ErrInvalidHistory = errors.New("invalid session history")
)
