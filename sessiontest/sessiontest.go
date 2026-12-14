// Package sessiontest is a contract test kit for [session.Session]
// implementations.
//
// An application that stores conversation history in its own database calls
// [Run] from a test, with a factory that returns a fresh, empty Session for
// one conversation:
//
//	func TestMySession(t *testing.T) {
//		sessiontest.Run(t, func(t *testing.T) session.Session {
//			return newMySession(t) // a new conversation, cleaned up with t.Cleanup
//		})
//	}
//
// [Run] runs one subtest per point of the Session contract, each on its own
// Session, through the public API only: Order, ConditionalAppend, Conflict,
// EmptyAppend, MonotonicVersions, Clear, FieldFidelity, CopyIsolation,
// AppendValidation, Context, ConcurrentAppend, and, when the Session
// implements [session.ItemRemover], PopItem.
//
// The kit uses synthetic items and its failure messages name the check and
// an item position, never item content. JSON payloads (arguments, reasoning
// and provider data, annotation data) are compared as JSON values, so a
// store that normalizes whitespace or key order passes. A store that
// validates items in Append passes too, as long as it rejects them with
// [session.ErrInvalidHistory] and changes nothing. The only goroutines
// the kit starts live in the ConcurrentAppend check and are joined before it
// returns.
//
// # For implementers of a Session
//
// The kit is extension API: it is for the authors of a [session.Session]
// implementation, run from their own test. Pass all checks, and your Session
// meets the contract of the session package. The checks rely on these
// properties of the implementation, besides the single-goroutine behaviors
// named above:
//
//   - A Session is safe for concurrent use. ConcurrentAppend starts eight
//     goroutines that each Load and Append six single-item batches at once,
//     retrying a [session.ErrConflict], and expects every item to appear
//     exactly once, in each goroutine's order, with a final version of at
//     least 48. Run the kit with -race to also catch unsynchronized state.
//   - The Session copies in both directions, with everything reachable from
//     an item (pointers, slices, json.RawMessage values, nested content
//     parts, annotations and provider data): CopyIsolation changes every such
//     piece of the appended and of the loaded items and compares afterwards.
//   - Every field of every item kind is stored and returned unchanged, JSON
//     payloads up to JSON equality.
//   - Versions start at 0, strictly increase on every Append of at least one
//     item, on Clear and on PopItem, and never repeat; an Append at any other
//     version fails with an error matching [session.ErrConflict] and changes
//     nothing; an empty Append at the current version returns that version.
//   - Load, Append and Clear return an error matching context.Canceled for a
//     cancelled context and change nothing. PopItem is checked only when the
//     Session implements [session.ItemRemover] (otherwise it is skipped).
//   - Append may validate items, but then it must reject a malformed item with
//     [session.ErrInvalidHistory] and change nothing; accepting it is allowed.
//
// What the kit does not check: persistence across restarts or processes,
// ordering guarantees between Sessions of different conversations, cleanup of
// the store, and behavior after the store is closed. The kit never closes a
// Session; closing and deleting the conversation belongs to the factory's
// t.Cleanup.
package sessiontest

import (
	"testing"

	"github.com/gogol-ai/agents-go/session"
)

// Run runs the Session contract checks against sessions made by newSession.
// newSession is called once per check, with that check's *testing.T, and
// must return an empty Session for a new conversation, independent of every
// Session returned by earlier calls (the checks assume version 0 and no
// items); register cleanup of the conversation with t.Cleanup. Run executes
// the checks one after the other as subtests of t (none is parallel), from
// the goroutine of t, and keeps neither t nor newSession after it returns. A
// nil t or newSession, or a newSession that returns a nil Session, panics.
// Run is for use in tests only; it does not retain the Sessions it creates.
func Run(t *testing.T, newSession func(t *testing.T) session.Session) {
	t.Helper()
	run(&realTester{T: t}, func(tt tester) session.Session { return newSession(tt.testingT()) })
}

// tester is the part of *testing.T the checks use, so that the kit's own
// tests can run the checks against broken Sessions and observe the failures.
type tester interface {
	Helper()
	Errorf(format string, args ...any)
	Fatalf(format string, args ...any)
	Skipf(format string, args ...any)
	Run(name string, f func(t tester))
	testingT() *testing.T
}

type realTester struct{ *testing.T }

func (r *realTester) Run(name string, f func(t tester)) {
	r.T.Run(name, func(t *testing.T) { f(&realTester{T: t}) })
}

func (r *realTester) testingT() *testing.T { return r.T }

type check struct {
	name string
	fn   func(t tester, s session.Session)
}

var checks = []check{
	{"Order", checkOrder},
	{"ConditionalAppend", checkConditionalAppend},
	{"Conflict", checkConflict},
	{"EmptyAppend", checkEmptyAppend},
	{"MonotonicVersions", checkMonotonicVersions},
	{"Clear", checkClear},
	{"FieldFidelity", checkFieldFidelity},
	{"CopyIsolation", checkCopyIsolation},
	{"AppendValidation", checkAppendValidation},
	{"Context", checkContext},
	{"ConcurrentAppend", checkConcurrentAppend},
	{"PopItem", checkPopItem},
}

func run(t tester, newSession func(t tester) session.Session) {
	t.Helper()
	for _, c := range checks {
		t.Run(c.name, func(tt tester) {
			tt.Helper()
			c.fn(tt, newSession(tt))
		})
	}
}
