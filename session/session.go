// Package session defines the conversation Session contract: a versioned
// history with optimistic concurrency, the in-memory implementation, and the
// stable JSON codec of one item. Persistent implementations live in other
// packages such as sqlsession; sessiontest checks any implementation against
// the contract.
//
// A Run given a Session with runner.WithSession loads the history, runs on
// top of it, and appends its new items in one conditional write when it
// completes:
//
//	sess := session.NewMemory()
//	_, err := r.Run(ctx, ag, items.UserMessage("My name is Ada."), runner.WithSession(sess))
//	...
//	res, err := r.Run(ctx, ag, items.UserMessage("What is my name?"), runner.WithSession(sess))
//
// Every state of a history has a [Version]. A writer appends on top of the
// version it loaded, and an append at a version that is not current fails
// with [ErrConflict] and stores nothing, so two Runs on one conversation
// never interleave their items: the later one fails and can be run again.
// A failed or paused Run writes nothing.
//
// To keep conversations in your own storage, implement [Session] (three
// methods; the contract is on the type), store items with [EncodeItem] and
// [DecodeItem], and run sessiontest.Run against it. [ItemRemover] is an
// optional extension for removing the last item.
package session

import (
	"context"

	"github.com/gogol-ai/agents-go/items"
)

// Version identifies one state of a Session's history. An empty
// Session that has never been written has version 0. Every successful
// mutation makes it strictly greater, and it never returns to an earlier
// value for the same conversation, not even after Clear.
//
// Version is immutable. Treat it as opaque except for passing it back to
// [Session.Append]; the zero value is the version of a Session never written.
type Version uint64

// History is a Session's complete history at one version.
//
// It is a snapshot owned by the caller: Items are deep copies, so the caller
// may modify them freely without affecting the Session (see the Copying rule
// of [Session]). Concurrency: not concurrent-safe (plain data). The zero
// value is an empty history at version 0.
type History struct {
	// Items are the stored items in the order they were appended. They are
	// independent of the Session's storage.
	Items []items.Item
	// Version identifies this state of the history. Pass it to
	// [Session.Append] to append on top of exactly this state.
	Version Version
}

// Session stores the ordered conversation history of one conversation, so
// that separate Runs with runner.WithSession can continue it.
//
// # Contract
//
// Every implementation, whether in memory, SQL, or application-owned
// storage, must meet all of the following:
//
//  1. Order. Load returns items in the order they were appended.
//  2. Atomic conditional append. Append stores the whole batch and advances
//     the version only if the current version equals expected; otherwise it
//     changes nothing and returns an error matching [ErrConflict]. A
//     storage failure must never leave part of a batch visible. In SQL this
//     is one transaction that compares and bumps a revision column, inserts
//     the items, and rolls back when the revision did not match.
//  3. Monotonic versions. Append of at least one item, Clear, and a removing
//     PopItem make the version strictly greater; it never repeats for the
//     same conversation.
//  4. Copying. Implementations never retain caller memory passed to Append
//     and never return memory they still hold: Item pointers,
//     [items.FunctionCall.Arguments] bytes, [items.Reasoning.Summary] and
//     [items.Reasoning.Data], [items.ProviderItem.Data], [items.Item.Content] with its
//     parts and their [items.ContentPart.Data] bytes, and [items.Item.Annotations]
//     with their [items.Annotation.Data] bytes are copied in both directions.
//     Every Item field, including [items.Item.ID], is stored. A Session that
//     keeps an item's kind but drops its new fields hands back items that
//     fail validation, so the next Run fails with
//     [ErrInvalidHistory] before its first model call. The one
//     exception is [items.Item.Annotations]: an assistant item without them is
//     valid, so a Session that drops them only loses citations.
//  5. Context. Every method honors ctx in blocking operations and returns an
//     error matching ctx.Err() when it is done. If an interrupted write's
//     outcome is unknown, it returns an error; callers can Load and compare
//     the version to find out.
//  6. Errors. Storage failures are returned, never dropped or partially
//     applied.
//  7. Concurrency. Methods are safe for concurrent use by multiple
//     goroutines. The conditional Append is the only coordination the Runner
//     relies on; it holds no lock across a Run, and a mutex around each
//     method alone would not make load, run, and append atomic.
//
// Test an implementation against all of these with the contract test kit in
// the sessiontest package.
//
// # Category, errors, and ownership
//
// Concurrency category: concurrent-safe, as rule 7 requires of every
// implementation; the SDK's own implementation is [Memory]. Interface values
// are used as given: a nil Session is not valid and makes the Runner method
// that receives it fail (or panic when called directly); there is no zero
// value for an interface. The errors a caller may match are [ErrConflict]
// (rule 2), [ErrInvalidHistory] (rule 4), and the error of ctx (rule 5),
// each with [errors.Is] and also through wrapping. The Session does not own
// the items a caller passes to Append beyond the call, and the caller owns
// every Item that Load returns (rule 4).
//
// # Identity and ownership
//
// A Session value represents exactly one conversation. Persistent
// implementations take the conversation's identifier, and any storage
// handle owned by the application, when they are constructed. The SDK never
// closes or releases a Session; implementations that hold resources document
// their own Close. Neither Runners nor Agents store Sessions.
//
// A Session stores no Agent identity, instructions, or execution budgets.
type Session interface {
	// Load returns the complete history in logical order and its version.
	Load(ctx context.Context) (History, error)
	// Append atomically adds items after the existing history if the current
	// version equals expected, and returns the new version. Appending no
	// items changes nothing and returns the current version.
	Append(ctx context.Context, expected Version, list []items.Item) (Version, error)
	// Clear removes every item and advances the version.
	Clear(ctx context.Context) error
}

// ItemRemover is implemented by Sessions that can remove their most
// recent item. Detect it with a type assertion.
//
// PopItem removes and returns the most recent item and advances the version.
// On an empty Session it returns ok == false and a nil error. Removing a
// tool result leaves its call unanswered, which makes the history invalid
// for the next Run ([ErrInvalidHistory]) until the call is removed too. The
// caller owns the returned item. PopItem follows rules 4, 5 and 7 of
// [Session]: it honors ctx and is concurrent-safe, and the returned error
// matches the error of ctx when ctx is done.
type ItemRemover interface {
	PopItem(ctx context.Context) (item items.Item, ok bool, err error)
}
